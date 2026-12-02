"""Streaming H2O in the shared niahLogKV evaluation protocol."""
import torch

from ._vendor.niahlogkv.litgpt.kv_compression import _with_ratios
from .compressor import H2OCompressor
from .kv_cache import CompressedKVCache


class ReferenceCache(CompressedKVCache):
    def allocate(self, template):
        capacity = self.compressor.max_capacity_prompt
        groups, dim = template.shape[-3], template.shape[-1]
        shape = (1, groups, capacity + self.stream_chunk_size, dim)
        self._k = template.new_empty(shape)
        self._v = template.new_empty(shape)
        self.accumulated = template.new_empty((1, groups, capacity), dtype=torch.float32)
        return sum(t.untyped_storage().nbytes() for t in (self._k, self._v, self.accumulated))

    def rewind(self):
        k, v = self._k, self._v
        self.reset()
        self._k, self._v = k, v

    def _stream(self, q, k, v):
        if not self.processed_tokens:
            self.prefill_tokens = q.size(2)
        output = super()._stream(q, k, v)
        retained = self.accumulated[..., :self.length]
        retained.copy_(self.scores)
        self.scores = retained
        return output


def snapshot(model, processed_tokens):
    counts = dict.fromkeys(("recent_slots", "exact_slots", "dense_slots", "hierarchical_slots",
                            "layer_group_count", "retained_slots"), 0)
    for block in model.transformer.h:
        row = block.attn.h2o_cache.snapshot()
        if row["processed_tokens"] != processed_tokens:
            raise ValueError("H2O cache disagrees with evaluator token count")
        for key in counts:
            counts[key] += row[key]
    return _with_ratios(dict(counts, processed_tokens=processed_tokens))


def install_backend(evaluator, backend, provenance, settings, capacity_per_layer=None, target_cache_bytes=None):
    class RecordedLM(evaluator.LogKVLM):
        baseline_provenance = dict(provenance, model_backend=backend)

    if backend != "h2o":
        evaluator.LogKVLM = RecordedLM
        return
    if capacity_per_layer is not None or target_cache_bytes is None:
        raise ValueError("The full H2O protocol requires a reference byte budget")

    chunk = settings["prefill_chunk_size"]

    class H2OLM(RecordedLM):
        def _prefill_chunk(self):
            return chunk

        def _set_eval_cache(self):
            if self._eval_cache_ready:
                self._reset_eval_cache()
                return
            dtype_size = next(self.model.parameters()).element_size()
            layers, groups = self.config.n_layer, self.config.n_query_groups
            kv_bytes = 2 * self.config.head_size * dtype_size
            per_position = layers * groups * (kv_bytes + 4)
            slack = layers * groups * chunk * kv_bytes
            capacity = (target_cache_bytes - slack) // per_position
            compressor = H2OCompressor(max_capacity_prompt=capacity, window_size=capacity // 2,
                                       streaming=True, score_chunk_size=settings["score_chunk_size"],
                                       gqa_score_agg=settings["gqa_score_agg"])
            allocated = 0
            for layer, block in enumerate(self.model.transformer.h):
                cache = ReferenceCache(layer, compressor=compressor, stream_chunk_size=chunk)
                template = block.attn.qkv.weight.new_empty(1, groups, 0, self.config.head_size)
                allocated += cache.allocate(template)
                block.attn.h2o_cache = cache
            if not 0 <= target_cache_bytes - allocated < per_position:
                raise RuntimeError(f"H2O allocated {allocated} bytes for a {target_cache_bytes}-byte target")
            dense = layers * groups * kv_bytes * self.model.max_seq_length
            self.cache_budget = dict(method="H2O", allocation="fixed", entries_per_layer=[capacity] * layers,
                                     persistent_cache_bytes=allocated, reference_logkv_bytes=target_cache_bytes,
                                     target_cache_bytes=target_cache_bytes, dense_cache_bytes=dense,
                                     allocated_fraction_of_dense=allocated / dense,
                                     unused_reference_bytes=target_cache_bytes - allocated,
                                     prefill_chunk=chunk, prefill_slack_bytes=slack,
                                     selection=compressor.config())
            self._eval_cache_ready = True

        def _reset_eval_cache(self):
            for block in self.model.transformer.h:
                block.attn.h2o_cache.rewind()

    evaluator.LogKVLM = H2OLM
    evaluator.cache_compression_snapshot = snapshot
