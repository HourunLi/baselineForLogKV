"""Frozen Qwen3 attention and per-request cache accounting for the LogKV harness."""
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
        processed_tokens=processed_tokens, layer_group_count=lanes, retained_slots=slots,
        dense_slots=dense,
        persistent_cache_bytes=allocated, dense_live_bytes=dense_bytes,
        kv_byte_compression_factor=dense_bytes / allocated,
    ))


def install_backend(evaluator, row, provenance):
    class BaselineLM(evaluator.LogKVLM):
        baseline_provenance = dict(provenance, model_backend=NAME)
        turn_reserve = row["turn_reserve"]
        full_prompt_prefill = False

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

        def score_forward(self, tokens, ctx_len):
            return self._forward(tokens, 0, ctx_len - 1)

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
