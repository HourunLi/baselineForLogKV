"""Freeze the document cache before any question, choice or continuation is forwarded."""
import torch

from . import method
from ._vendor.niahlogkv.litgpt.kv_compression import _with_ratios


def causal(q, k, v):
    """Bottom-right causal GQA without a quadratic mask on CUDA."""
    if q.is_cuda:
        from flash_attn import flash_attn_func
        y = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True)
        return y.transpose(1, 2)
    rows, length = q.size(2), k.size(2)
    mask = None if rows == 1 else torch.ones(rows, length, device=q.device, dtype=torch.bool).tril_(length - rows)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


class LayerCache:
    def __init__(self, cache):
        self.cache = cache
        self.reset()

    def reset(self):
        self.cache.reset()
        self.processed_tokens = 0
        self.document_tokens = self.first_compressed_read = None
        self.isolate_prefix = False

    def freeze(self):
        if hasattr(self.cache, "freeze"):
            self.cache.freeze()
        self.document_tokens = self.processed_tokens
        self.document_kept = self.cache.length

    def __call__(self, q, k, v, *, need_output=True):
        cache = self.cache
        if not self.isolate_prefix and self.first_compressed_read is None and self.processed_tokens > cache.length:
            self.first_compressed_read = self.processed_tokens
        self.processed_tokens += k.size(2)
        if self.document_tokens is None:
            # A sliding window drops old rows within the very first overflowing block.
            if (self.first_compressed_read is None and hasattr(cache, "window_capacity")
                    and self.processed_tokens > cache.window_capacity):
                self.first_compressed_read = cache.window_capacity
            return cache.prefill(q, k, v, causal, need_output=need_output)

        # The document is immutable. Questions, answers and turns share the exact append area.
        start = cache.length
        end = start + k.size(2)
        if end > cache.k.size(2):
            raise ValueError(f"Interaction exceeds the reserved KV area by {end - cache.k.size(2)} tokens")
        cache.k[:, :, start:end].copy_(k)
        cache.v[:, :, start:end].copy_(v)
        cache.length = end
        if not need_output:
            return None
        begin = self.document_kept if self.isolate_prefix else 0
        return causal(q, cache.k[:, :, begin:end], cache.v[:, :, begin:end])


def snapshot(model, processed_tokens):
    layers = [block.attn.method_cache for block in model.transformer.h]
    if any(c.processed_tokens != processed_tokens or c.document_tokens is None for c in layers):
        raise RuntimeError("Expected a frozen cache with exactly the forwarded token count")
    groups = model.config.n_query_groups
    lanes = len(layers) * groups
    allocated = sum(c.cache.allocated_bytes for c in layers)
    dense = lanes * processed_tokens
    dense_bytes = dense * 4 * model.config.head_size
    first_read = min((c.first_compressed_read for c in layers if c.first_compressed_read is not None), default=None)
    return _with_ratios(dict(
        first_compressed_read=first_read, processed_tokens=processed_tokens, layer_group_count=lanes,
        retained_slots=sum(c.cache.length for c in layers) * groups, dense_slots=dense,
        persistent_cache_bytes=allocated, dense_live_bytes=dense_bytes,
        kv_byte_compression_factor=dense_bytes / allocated, query_visibility="query_agnostic",
        document_tokens=layers[0].document_tokens, document_slots=sum(c.document_kept for c in layers) * groups,
        appended_tokens=processed_tokens - layers[0].document_tokens,
    ))


def install_backend(evaluator, row, provenance):
    class BaselineLM(evaluator.LogKVLM):
        baseline_provenance = dict(provenance, model_backend=method.NAME, query_visibility="query_agnostic")
        turn_reserve = row["turn_reserve"]
        full_prompt_prefill = False

        def _prefill_chunk(self):
            return 2048

        def _set_eval_cache(self):
            if not self._eval_cache_ready:
                caches = method.build(self.model, row["cache_plan"], row["suffix_reserve"])
                self.allocated = sum(cache.allocated_bytes for cache in caches)
                if self.allocated != row["cache_plan"]["allocated_bytes"] or self.allocated > row["kv_budget_bytes"]:
                    raise RuntimeError(f"Unexpected {method.NAME} cache allocation: {self.allocated} bytes")
                self.layers = [LayerCache(cache) for cache in caches]
                for block, layer in zip(self.model.transformer.h, self.layers, strict=True):
                    block.attn.method_cache = layer
                self._eval_cache_ready = True
            self._reset_eval_cache()

        def _reset_eval_cache(self):
            self.model.isolated_prefix_length = 0
            for layer in self.layers:
                layer.reset()

        def score_forward(self, tokens, ctx_len):
            first = self._forward(tokens[:ctx_len], 0, ctx_len - 1)
            rest = self._forward(tokens[ctx_len:], ctx_len, 0)
            return torch.cat((first, rest), dim=1)

        def _forward(self, tokens, start, lm_head_start):
            if start:
                return super()._forward(tokens, start, lm_head_start)
            cut = tokens.numel() - self.suffix_tokens
            prefix = self.prefix_tokens
            if not 0 <= prefix < cut or cut > tokens.numel():
                raise ValueError("Prompt truncation left no usable document before the question")
            self.model.isolated_prefix_length = prefix
            out = super()._forward(tokens[prefix:cut], prefix, min(lm_head_start, cut) - prefix)
            for layer in self.layers:
                layer.freeze()
            if prefix:
                # Math.Find repeats a question before the list. Encode that question in
                # isolation, then expose both cached segments to the trailing question.
                for layer in self.layers:
                    layer.isolate_prefix = True
                    if layer.first_compressed_read is not None:
                        layer.first_compressed_read += prefix
                super()._forward(tokens[:prefix], 0, prefix)
                for layer in self.layers:
                    layer.isolate_prefix = False
            if self.suffix_tokens:
                out = super()._forward(tokens[cut:], cut, lm_head_start - cut)
            return out

        def report_budget(self, samples):
            target = row["kv_budget_bytes"]
            dense = self.model.max_seq_length * self.config.n_layer * self.config.n_query_groups * 4 * self.config.head_size
            self.cache_budget = dict(
                method=method.NAME, reference_logkv_bytes=target, persistent_cache_bytes=self.allocated,
                dense_cache_bytes=dense, dense_persistent_cache_bytes=dense,
                dense_reference_window_tokens=self.model.max_seq_length, target_compression_factor=dense / target,
                difference_from_reference_bytes=self.allocated - target, kv_byte_compression_factor=dense / self.allocated,
                suffix_reserve=row["suffix_reserve"], cache_plan=row["cache_plan"],
                byte_scope="All persistent KV capacity and scores, excluding shared RoPE and transient workspace",
            )
            print(f"{method.NAME} allocated {self.allocated} bytes, P3 target {target}", flush=True)

    evaluator.LogKVLM = BaselineLM
    evaluator.cache_compression_snapshot = snapshot
