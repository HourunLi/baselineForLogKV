"""Document-only streaming PyramidKV, using this branch's KVCache-Factory selector."""
from pyramidkv.options import matched_capacities

NAME = "PyramidKV"
SOURCE_FILES = ["kvbench/method.py", "pyramidkv/options.py", "pyramidkv/compressor.py"]


def plan(window, target_bytes, layers, groups, dim, reserve):
    # Reserve the same suffix space in every layer before computing the pyramid.
    # The top layer of a full-budget pyramid can be smaller than a PPL tail.
    slot_bytes = 4 * groups * dim  # one BF16 K/V pair per GQA group
    slots = target_bytes // slot_bytes - layers * reserve
    capacities = matched_capacities(layers, window - reserve, slots, 64, 20)
    return dict(document_capacities=capacities, allocated_bytes=(sum(capacities) + layers * reserve) * slot_bytes,
                slot_bytes=slot_bytes, window_size=64, beta=20, kernel_size=7, pooling="maxpool", gqa_score_agg="mean")


def build(model, plan, reserve):
    from pyramidkv.compressor import PyramidKVCompressor

    capacities = plan["document_capacities"]
    cfg = model.config

    class DocumentPyramid(PyramidKVCompressor):
        def stream_capacity(self, layer_idx):
            return capacities[layer_idx] - self.window_size

    selector = DocumentPyramid(cfg.n_layer, streaming=True, window_size=plan["window_size"], beta=plan["beta"],
                               kernel_size=plan["kernel_size"], pooling=plan["pooling"], gqa_score_agg=plan["gqa_score_agg"])
    return [Cache(i, selector, capacities[i], reserve, block.attn.qkv.weight, cfg.n_query_groups, cfg.head_size)
            for i, block in enumerate(model.transformer.h)]


class Cache:
    def __init__(self, layer, selector, capacity, reserve, weight, groups, dim):
        self.layer, self.selector, self.capacity = layer, selector, capacity
        self.k = weight.new_empty(1, groups, capacity + reserve, dim)
        self.v = weight.new_empty(self.k.shape)
        self.allocated_bytes = self.k.untyped_storage().nbytes() + self.v.untyped_storage().nbytes()
        self.reset()

    def reset(self):
        self.length = 0

    def prefill(self, q, k, v, causal):
        end = self.length + k.size(2)
        if end <= self.k.size(2):
            # Until freeze, the unused suffix can hold the current document block.
            self.k[:, :, self.length:end].copy_(k)
            self.v[:, :, self.length:end].copy_(v)
            k, v = self.k[:, :, :end], self.v[:, :, :end]
        elif self.length:
            import torch
            k = torch.cat((self.k[:, :, :self.length], k), dim=2)
            v = torch.cat((self.v[:, :, :self.length], v), dim=2)

        output = causal(q, k, v)
        if end > self.capacity:
            kept_k, kept_v = self.selector.stream_evict(self.layer, q, k, v)
            self.k[:, :, :self.capacity].copy_(kept_k)
            self.v[:, :, :self.capacity].copy_(kept_v)
        self.length = min(self.capacity, end)
        return output
