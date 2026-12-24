"""Streaming SnapKV selection on document blocks only, before the question arrives."""

from snapkv.options import SnapKVSettings

NAME = "SnapKV"
SOURCE_FILES = ["kvbench/method.py", "snapkv/compressor.py", "snapkv/options.py"]


def plan(window, target_bytes, layers, groups, dim, reserve):
    # Each retained position stores one BF16 key and value per KV head.
    position_bytes = layers * groups * dim * 4
    slots = min(window, target_bytes // position_bytes)
    capacity = slots - reserve
    settings = SnapKVSettings(layers, capacity)
    return dict(document_capacities=[capacity] * layers, allocated_bytes=slots * position_bytes,
                selection=settings.config(), allocation="BF16 KV including reserved suffix, temporary scores")


class Cache:
    def __init__(self, layer, method, weight, groups, dim, reserve):
        self.layer = layer
        self.method = method
        shape = (1, groups, method.max_capacity_prompt + reserve, dim)
        self.k = weight.new_empty(shape)
        self.v = weight.new_empty(shape)
        self.allocated_bytes = self.k.untyped_storage().nbytes() + self.v.untyped_storage().nbytes()
        self.reset()

    def reset(self):
        self.length = 0

    def prefill(self, q, k, v, causal, *, need_output=True):
        import torch

        capacity = self.method.max_capacity_prompt
        end = self.length + k.size(2)
        # Before the query, spare suffix slots can hold a temporary block.
        in_cache = end <= self.k.size(2)
        if in_cache:
            self.k[:, :, self.length:end].copy_(k)
            self.v[:, :, self.length:end].copy_(v)
            k, v = self.k[:, :, :end], self.v[:, :, :end]
        elif self.length:
            k = torch.cat((self.k[:, :, :self.length], k), dim=2)
            v = torch.cat((self.v[:, :, :self.length], v), dim=2)
        output = causal(q, k, v) if need_output else None
        if end > capacity:
            keep = self.method.stream_indices(self.layer, q, k)
            if in_cache and self.k.size(2) > 2 * capacity:
                # For an oversized suffix, one compact temporary at a time is cheaper.
                self.k[:, :, :capacity].copy_(k.gather(2, keep))
                self.v[:, :, :capacity].copy_(v.gather(2, keep))
            else:
                if in_cache:
                    # Read old K into a fresh buffer before reusing its storage for V.
                    # With concatenated inputs both original buffers are already free.
                    self.k, self.v = torch.empty_like(self.k), self.k
                torch.gather(k, 2, keep, out=self.k[:, :, :capacity])
                torch.gather(v, 2, keep, out=self.v[:, :, :capacity])
        self.length = min(end, capacity)
        return output


def build(model, plan, reserve):
    from snapkv.compressor import StreamingSnapKV

    cfg = model.config
    method = StreamingSnapKV(cfg.n_layer, plan["document_capacities"][0])
    return [Cache(i, method, block.attn.qkv.weight, cfg.n_query_groups, cfg.head_size, reserve)
            for i, block in enumerate(model.transformer.h)]
