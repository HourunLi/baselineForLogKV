"""Frozen Qwen3 attention and per-request cache accounting for the LogKV harness."""
import torch

from ._vendor.niahlogkv.litgpt.kv_compression import _with_ratios
from .budget import NAME
from . import cascade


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
        prefill_kept=caches[0].prefill_kept,
        processed_tokens=processed_tokens, layer_group_count=lanes, retained_slots=slots,
        dense_slots=dense,
        persistent_cache_bytes=allocated, dense_live_bytes=dense_bytes,
        kv_byte_compression_factor=dense_bytes / allocated,
    ))


def install_backend(evaluator, row, provenance):
    class BaselineLM(evaluator.LogKVLM):
        baseline_provenance = dict(provenance, model_backend=NAME)
        turn_reserve = row["turn_reserve"]
        prefix_tokens = suffix_tokens = 0
        suffix_reserve = row["suffix_reserve"]
        skip_unscored_label = True

        def _prefill_chunk(self):
            return 4096

        def _set_eval_cache(self):
            if not self._eval_cache_ready:
                for block in self.model.transformer.h:
                    block.attn.method_cache = cascade.CascadeCache(
                        row["kv_capacity_per_layer"], self.model.cos[None], self.model.sin[None]
                    )
                self._eval_cache_ready = True
            self._reset_eval_cache()

        def _reset_eval_cache(self):
            self.reserve = 0
            for block in self.model.transformer.h:
                block.attn.method_cache.reset()

        def score_forward(self, tokens, ctx_len, *, rolling=False):
            if rolling:
                # A rolling window is one causal stream with no separate question.
                return self._prefill_document(tokens, ctx_len - 1, reserve=0)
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
            # Turns requests no document logits. A one-token native prompt still needs its last row.
            reserve = self.turn_reserve if lm_head_start == tokens.numel() else self.suffix_reserve
            required = self.reserve + prefix + self.suffix_tokens
            if required > reserve:
                raise ValueError(f"Question and continuation need {required} slots, reserved {reserve}")
            if not self.suffix_tokens:
                return self._prefill_document(tokens, lm_head_start, reserve)
            if lm_head_start < cut:
                raise ValueError("Scoring must start in the question, after the document")
            self._prefill_document(tokens[prefix:cut], cut - prefix, reserve)
            if prefix:
                # Math.Find repeats the question before the list. Store it only after
                # freezing the document. Negative RoPE positions preserve relative distances.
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
            for block in self.model.transformer.h:
                block.attn.method_cache.reset(reserve)
            result = super()._forward(tokens, 0, lm_head_start)
            for block in self.model.transformer.h:
                block.attn.method_cache.freeze(self.prefix_tokens)
            return result

        def report_budget(self, samples):
            target = row["kv_budget_bytes"]
            peak = max((x["persistent_cache_bytes"] for x in samples), default=0)
            if peak > target:
                raise RuntimeError(f"Persistent cache exceeds P3: {peak} > {target}")
            dense = self.model.max_seq_length * self.config.n_layer * self.config.n_query_groups * 4 * self.config.head_size
            self.cache_budget = dict(
                method=NAME, allocation="64 sinks + 8 cascades + BF16 EMA", reference_logkv_bytes=target,
                persistent_cache_bytes=peak, byte_scope="max request cache storage including capacity and method-specific buffers",
                dense_cache_bytes=dense, dense_reference_window_tokens=self.model.max_seq_length,
                target_compression_factor=dense / target, difference_from_reference_bytes=peak - target,
                kv_byte_compression_factor=dense / peak if peak else None,
                levels=8, sinks=64, stride=4096, beta=cascade.CascadeCache.beta,
            )
            print(f"{NAME} max persistent allocation {peak} bytes, P3 target {target}", flush=True)

    evaluator.LogKVLM = BaselineLM
    evaluator.cache_compression_snapshot = snapshot
