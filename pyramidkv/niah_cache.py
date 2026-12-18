"""Streaming PyramidKV at the reference LM's measured persistent-cache budget."""
import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from .compressor import PyramidKVCompressor
from .kv_cache import CompressedKVCache
from .options import matched_capacities
from ._vendor.niahlogkv.litgpt.kv_compression import _with_ratios


class MatchedPyramid(PyramidKVCompressor):
    def __init__(self, layers, window, slots, window_size=64, **selection):
        super().__init__(layers, max(slots // layers, window_size + 1), window_size=window_size,
                         streaming=True, **selection)
        self.capacities = matched_capacities(layers, window, slots, window_size, self.beta)

    def stream_capacity(self, layer_idx):
        return self.capacities[layer_idx] - self.window_size


class ReferenceCache(CompressedKVCache):
    @staticmethod
    def attention(q, k, v):
        t, length = q.size(2), k.size(2)
        mask = causal_lower_right(t, length) if 1 < t < length else None
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=t == length,
                                              enable_gqa=q.size(1) != k.size(1))


def snapshot(model, processed_tokens):
    counts = dict.fromkeys(("recent_slots", "exact_slots", "dense_slots", "hierarchical_slots",
                            "layer_group_count", "retained_slots"), 0)
    for block in model.transformer.h:
        row = block.attn.pyramid_cache.snapshot()
        if row["processed_tokens"] != processed_tokens:
            raise ValueError("PyramidKV cache disagrees with evaluator token count")
        for key in counts:
            counts[key] += row[key]
    return _with_ratios(dict(counts, processed_tokens=processed_tokens))


def install_backend(evaluator, backend, provenance, settings=None, capacity_per_layer=None, target_cache_bytes=None,
                    expected_schedule=None):
    class RecordedLM(evaluator.LogKVLM):
        baseline_provenance = dict(provenance, model_backend=backend)

    if backend != "pyramidkv":
        evaluator.LogKVLM = RecordedLM
        return

    selection = dict(settings or {})
    chunk_size = selection.pop("prefill_chunk_size", None)

    class PyramidLM(RecordedLM):
        def _prefill_chunk(self):
            return self.log_kv_prefill_block if chunk_size is None else chunk_size

        def _set_eval_cache(self):
            if self._eval_cache_ready:
                self._reset_eval_cache()
                return
            if target_cache_bytes is None:
                super()._set_eval_cache()
                reference_bytes = self.cache_budget["persistent_cache_bytes"]
                dense = self.cache_budget["dense_cache_bytes"]
                self.model.clear_kv_cache()
                if torch.device(self._device).type == "cuda":
                    with torch.cuda.device(self._device):
                        torch.cuda.empty_cache()
                slot_bytes = dense // (self.config.n_layer * self.model.max_seq_length)
            else:
                dtype_size = next(self.model.parameters()).element_size()
                slot_bytes = 2 * self.config.n_query_groups * self.config.head_size * dtype_size
                dense = slot_bytes * self.config.n_layer * self.model.max_seq_length
                reference_bytes = target_cache_bytes
            target = reference_bytes if capacity_per_layer is None else capacity_per_layer * slot_bytes * self.config.n_layer
            method = MatchedPyramid(self.config.n_layer, self.model.max_seq_length, target // slot_bytes, **selection)
            if expected_schedule is not None and method.capacities != expected_schedule:
                raise ValueError("PyramidKV layer capacities differ from the planned Qwen3-8B BF16 allocation")
            allocated = 0
            for layer, block in enumerate(self.model.transformer.h):
                cache = ReferenceCache(layer, method)
                weight = block.attn.qkv.weight
                template = weight.new_empty(1, self.config.n_query_groups, 0, self.config.head_size)
                cache.allocate(template, method.capacities[layer])
                block.attn.pyramid_cache = cache
                allocated += sum(t.untyped_storage().nbytes() for t in (cache._k, cache._v))
            if not 0 <= target - allocated < slot_bytes:
                raise RuntimeError(f"PyramidKV allocated {allocated} bytes for a {target}-byte target")
            self.cache_budget = dict(method="PyramidKV", allocation="fixed", entries_per_layer=method.capacities,
                                     selection=method.config(), prefill_chunk=self._prefill_chunk(),
                                     persistent_cache_bytes=allocated, target_cache_bytes=target, reference_logkv_bytes=reference_bytes,
                                     dense_persistent_cache_bytes=dense,
                                     dense_reference_window_tokens=self.model.max_seq_length,
                                     kv_byte_compression_factor=dense / allocated,
                                     kv_byte_retention_ratio=allocated / dense, kv_byte_saving_ratio=1 - allocated / dense,
                                     dense_cache_bytes=dense, allocated_fraction_of_dense=allocated / dense,
                                     reference_fraction_of_dense=reference_bytes / dense,
                                     unused_reference_bytes=reference_bytes - allocated)
            if evaluator._is_main():
                print(f"PyramidKV: {method.capacities[0]} to {method.capacities[-1]} slots from first to last layer, "
                      f"{allocated}/{target} bytes, {dense / allocated:.2f}x vs BF16 Full KV", flush=True)
            self._eval_cache_ready = True

        def _reset_eval_cache(self):
            for block in self.model.transformer.h:
                block.attn.pyramid_cache.rewind()

    evaluator.LogKVLM = PyramidLM
    evaluator.cache_compression_snapshot = snapshot
