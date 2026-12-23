# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM v0.24.0 (see docs/turboquant.md).
"""TurboQuant 4-bit NC with identity page mapping and a portable reference codec."""
import math
import torch

from .centroids import get_centroids

BLOCK = 16
SLOT = 134
KEY_BYTES = 66
DECODE_THRESHOLD = 128


def _pack(values):
    values = values.to(torch.uint8)
    return values[..., ::2] | (values[..., 1::2] << 4)


def _indices(packed):
    return torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()


class Codec:
    def __init__(self, dim, device):
        if dim != 128:
            raise ValueError("The pinned Qwen3 layout requires head dimension 128")
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.size(0) < dim:
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
        self.pi = (h / math.sqrt(dim)).to(device)
        self.centroids = get_centroids(dim, 4).to(device)
        self.midpoints = (self.centroids[1:] + self.centroids[:-1]) / 2
        self.nbytes = sum(t.untyped_storage().nbytes() for t in (self.pi, self.centroids, self.midpoints))

    def encode(self, k, v):
        norm = k.float().norm(dim=-1, keepdim=True)
        rotated = (k.float() / (norm + 1e-8)) @ self.pi
        keys = torch.bucketize(rotated, self.midpoints, right=True)
        values = v.float()
        low = values.amin(-1, keepdim=True)
        scale = ((values.amax(-1, keepdim=True) - low) / 15).clamp_min(1e-8)
        codes = ((values - low) / scale + 0.5).clamp(0, 15)
        return torch.cat((_pack(keys), norm.half().view(torch.uint8), _pack(codes),
                          scale.half().view(torch.uint8), low.half().view(torch.uint8)), -1)

    def decode(self, data, *, continuation=False):
        keys = self.centroids[_indices(data[..., :64])]
        keys = keys * torch.rsqrt(keys.square().sum(-1, keepdim=True) + 1e-16)
        norm = data[..., 64:66].contiguous().view(torch.float16).float()
        scale, low = data[..., 130:].contiguous().view(torch.float16).float().chunk(2, dim=-1)
        values = _indices(data[..., 66:130]) * scale + low
        if continuation:
            return ((keys * norm).half() @ self.pi.half()).bfloat16(), values.half().bfloat16()
        return (keys * norm) @ self.pi, values

    def _write(self, cache, start, k, v):
        # vLLM kernels use [tokens, KV groups, head_dim].
        key, value = k[0].transpose(0, 1), v[0].transpose(0, 1)
        end = start + key.size(0)
        if end > cache.size(0) * BLOCK:
            raise ValueError("TurboQuant request exceeds reserved pages")
        if k.is_cuda:
            from .tq_kernels import triton_turboquant_store
            slots = torch.arange(start, end, dtype=torch.int32, device=k.device)
            triton_turboquant_store(key, value, cache, slots, self.pi, self.midpoints, 4, KEY_BYTES, 4)
        else:
            cache.flatten(0, 1)[start:end].copy_(self.encode(key, value))

    def store(self, k, v, reserve):
        pages = (k.size(2) + reserve + BLOCK - 1) // BLOCK
        cache = k.new_empty(pages, BLOCK, k.size(1), SLOT, dtype=torch.uint8)
        for start in range(0, k.size(2), 16384):
            sl = slice(start, start + 16384)
            self._write(cache, start, k[:, :, sl], v[:, :, sl])
        return cache

    def continue_attention(self, q, k, v, cache, old, causal):
        rows = q.size(2)
        self._write(cache, old, k, v)
        short = rows <= DECODE_THRESHOLD
        if q.is_cuda:
            from .tq_kernels import triton_turboquant_decode_attention, unpack
            if short:
                pages = torch.arange(cache.size(0), dtype=torch.int32, device=q.device).expand(rows, -1)
                lengths = torch.arange(old + 1, old + rows + 1, dtype=torch.int32, device=q.device)
                out = triton_turboquant_decode_attention(
                    q[0].transpose(0, 1), cache, pages, lengths, self.pi, self.centroids,
                    q.size(-1) ** -0.5, 4, KEY_BYTES, 4, norm_correction=True, PiT=self.pi,
                )
                return out.transpose(0, 1)[None]
            keys, values = unpack(cache, old, self.pi, self.centroids)
        else:
            length = old + rows if short else old
            packed = cache.flatten(0, 1)[:length].transpose(0, 1)[None]
            keys, values = self.decode(packed, continuation=not short)
            if short:
                return causal(q.float(), keys, values).to(q.dtype)
        # Large continuation: quantized history and original current chunk.
        keys = torch.cat((keys, k), 2)
        values = torch.cat((values, v), 2)
        return causal(q, keys, values)
