"""Frozen Qwen3 attention and per-request cache accounting for the LogKV harness."""
import torch

from ._vendor.niahlogkv.litgpt.kv_compression import _with_ratios
from .budget import NAME
from . import turboquant


def snapshot(model, processed_tokens):
    caches = [block.attn.method_cache for block in model.transformer.h]
    if any(c.processed_tokens != processed_tokens for c in caches):
        raise RuntimeError("Attention and evaluator disagree on forwarded token count")
    groups = model.config.n_query_groups
    lanes = len(caches) * groups
    slots = sum(c.length for c in caches) * groups
    allocated = sum(c.allocated_bytes for c in caches)
    dense = lanes * processed_tokens
    dense_bytes = dense * 4 * model.config.head_size
    first_read = min((c.first_compressed_read for c in caches if c.first_compressed_read is not None), default=None)
    return _with_ratios(dict(
        first_compressed_read=first_read,
        document_tokens=caches[0].document_tokens,
        document_slots=sum(c.prefill_kept for c in caches) * groups,
        appended_tokens=processed_tokens - caches[0].document_tokens,
        shared_quantizer_bytes=next((c.codec.nbytes for c in caches if c.packed is not None), 0),
        processed_tokens=processed_tokens, layer_group_count=lanes, retained_slots=slots,
        dense_slots=dense,
        persistent_cache_bytes=allocated, dense_live_bytes=dense_bytes,
        kv_byte_compression_factor=dense_bytes / allocated,
        prefill_kept=caches[0].prefill_kept,
    ))


def causal(q, k, v):
    """Bottom-right causal GQA. CUDA must never create a quadratic score mask."""
    if q.is_cuda:
        from flash_attn import flash_attn_func
        y = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True)
        return y.transpose(1, 2)
    rows, length = q.size(2), k.size(2)
    mask = None if rows == 1 else torch.ones(rows, length, device=q.device, dtype=torch.bool).tril_(length - rows)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


class LayerCache:
    def reset(self):
        self.k = self.v = None
        self.first_compressed_read = None
        self.document_tokens = 0
        self.isolate_prefix = False
        self.length = self.processed_tokens = self.prefill_kept = 0
        self.packed = None

    @property
    def allocated_bytes(self):
        if self.packed is not None:
            return self.packed.untyped_storage().nbytes()
        return self.k.untyped_storage().nbytes() + self.v.untyped_storage().nbytes()

    def allocate(self, like, capacity):
        self.k = like.new_empty(1, like.size(1), capacity, like.size(-1))
        self.v = torch.empty_like(self.k)
        self.length = 0

    def append(self, k, v):
        end = self.length + k.size(2)
        if end > self.k.size(2):
            raise ValueError("KV append exceeds the reserved capacity")
        self.k[:, :, self.length:end].copy_(k)
        self.v[:, :, self.length:end].copy_(v)
        self.length = end

    def __call__(self, q, k, v):
        if self.isolate_prefix:
            # The full leading question is processed in one call, without attending to the document.
            self.processed_tokens += k.size(2)
            if self.packed is not None:
                self.codec._write(self.packed, self.length, k, v)
                self.length += k.size(2)
            else:
                self.append(k, v)
            return causal(q, k, v)
        if self.first_compressed_read is None and self.packed is not None:
            self.first_compressed_read = self.processed_tokens
        self.processed_tokens += k.size(2)
        if self.packed is not None:
            output = self.codec.continue_attention(q, k, v, self.packed, self.length, causal)
            self.length += k.size(2)
            return output
        self.append(k, v)
        keys, values = self.k[:, :, :self.length], self.v[:, :, :self.length]
        return causal(q, keys, values)


def install_backend(evaluator, row, provenance):
    class BaselineLM(evaluator.LogKVLM):
        baseline_provenance = dict(provenance, model_backend=NAME)
        turn_reserve = row["turn_reserve"]
        prefix_tokens = suffix_tokens = 0
        skip_unscored_label = True  # The final question position predicts a single-token choice.

        def _prefill_chunk(self):
            return 4096

        def _set_eval_cache(self):
            if not self._eval_cache_ready:
                self.codec = turboquant.Codec(self.config.head_size, self.model.cos.device)
                for block in self.model.transformer.h:
                    block.attn.method_cache = LayerCache()
                self._eval_cache_ready = True
            self._reset_eval_cache()

        def _reset_eval_cache(self):
            self.reserve = 0
            self.model.isolated_prefix_length = 0
            for block in self.model.transformer.h:
                block.attn.method_cache.reset()

        def score_forward(self, tokens, ctx_len):
            # The final question row predicts the first target. No target participates in compression.
            self.reserve = tokens.numel() - ctx_len
            first = self._forward(tokens[:ctx_len], 0, ctx_len - 1)
            if not self.reserve:
                return first
            rest = self._forward(tokens[ctx_len:], ctx_len, 0)
            return torch.cat((first, rest), dim=1)

        def _forward(self, tokens, start, lm_head_start):
            if start:
                return super()._forward(tokens, start, lm_head_start)
            prefix = self.prefix_tokens
            cut = tokens.numel() - self.suffix_tokens
            if not 0 <= prefix < cut <= tokens.numel() or (prefix and not self.suffix_tokens):
                raise ValueError("Expected a nonempty document followed by the question")
            reserve = self.reserve + prefix + self.suffix_tokens
            if not self.suffix_tokens:
                # Turns sends the document separately. Its questions arrive in later calls.
                return self._prefill_document(tokens, lm_head_start, reserve)
            if lm_head_start < cut:
                raise ValueError("Scoring must start in the question, after the document")
            self._prefill_document(tokens[prefix:cut], cut - prefix, reserve)
            if prefix:
                # Math.Find repeats the question before the list. Store it only after
                # freezing the document. Negative RoPE positions preserve relative distances.
                self.model.isolated_prefix_length = prefix
                for block in self.model.transformer.h:
                    block.attn.method_cache.isolate_prefix = True
                try:
                    self.model(tokens[None, :prefix], input_pos=torch.arange(prefix, device=tokens.device),
                               input_pos_maxp1=prefix, lm_head_start=prefix)
                finally:
                    for block in self.model.transformer.h:
                        block.attn.method_cache.isolate_prefix = False
            return super()._forward(tokens[cut:], cut, lm_head_start - cut)

        def _prefill_document(self, tokens, lm_head_start, reserve):
            # Exact causal prefill, one layer's dense KV at a time. Earlier layers have already
            # completed attention over the entire prompt, so their dense buffers can be freed.
            model = self.model
            length, chunk = tokens.numel(), self._prefill_chunk()
            x = model.transformer.wte(tokens[None])
            if self.config.scale_embeddings:
                x.mul_(self.config.n_embd ** 0.5)

            pos = torch.arange(length, device=x.device)
            for index, block in enumerate(model.transformer.h):
                cache = block.attn.method_cache
                cache.document_tokens = length
                cache.allocate(x.new_empty(1, self.config.n_query_groups, 0, self.config.head_size), length + reserve if index < 2 or index >= self.config.n_layer - 2 else length)
                for a in range(0, length, chunk):
                    b = min(a + chunk, length)
                    out = block(x[:, a:b], model.cos[None, a:b], model.sin[None, a:b], None, pos[a:b], b)
                    if length <= chunk:
                        x = out
                    else:
                        x[:, a:b] = out
                    del out
                if 2 <= index < self.config.n_layer - 2:
                    cache.packed = self.codec.store(cache.k, cache.v, reserve)
                    cache.k = cache.v = None
                    cache.codec = self.codec
                cache.prefill_kept = cache.length
            return model.lm_head(model.transformer.ln_f(x[:, lm_head_start:]))

        def report_budget(self, samples):
            target = row["kv_budget_bytes"]
            peak = max((x["persistent_cache_bytes"] for x in samples), default=0)
            dense = self.model.max_seq_length * self.config.n_layer * self.config.n_query_groups * 4 * self.config.head_size
            self.cache_budget = dict(
                method=NAME, allocation="turboquant_4bit_nc, all positions, first and last two layers BF16", reference_logkv_bytes=target,
                persistent_cache_bytes=peak, byte_scope="max request cache storage including capacity and method-specific buffers",
                dense_cache_bytes=dense, dense_reference_window_tokens=self.model.max_seq_length,
                target_compression_factor=dense / target, difference_from_reference_bytes=peak - target,
                kv_byte_compression_factor=dense / peak if peak else None,
                shared_quantizer_bytes=max((x["shared_quantizer_bytes"] for x in samples), default=self.codec.nbytes),
            )
            print(f"{NAME} max persistent allocation {peak} bytes, P3 target {target}", flush=True)

    evaluator.LogKVLM = BaselineLM
    evaluator.cache_compression_snapshot = snapshot
