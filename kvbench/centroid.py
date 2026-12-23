# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CentroidKV prefill, adapted from jessica-hujie/CentroidKV@6a7f585.

Use integer capacities and head batches. Repeat the final merge ratio if
the upstream ten-round guard would leave the cache over budget.
"""

import torch

SINK, RECENT, BLOCK = 16, 64, 256


def _match(keys, remove):
    """Match even to odd keys within blocks, then rank edges across the whole head."""
    keys = keys / keys.norm(dim=-1, keepdim=True)
    end = keys.size(-2) // BLOCK * BLOCK
    scores, indices = [], []
    for part in (keys[..., :end, :], keys[..., end:, :]):
        if part.size(-2):
            blocks = part.unflatten(-2, (-1, min(part.size(-2), BLOCK)))
            sim = blocks[..., ::2, :] @ blocks[..., 1::2, :].transpose(-2, -1)
            score, index = sim.max(-1)
            scores.append(score.flatten(-2))
            indices.append(index.flatten(-2))
    scores = scores[0] if len(scores) == 1 else torch.cat(scores, -1)
    indices = indices[0] if len(indices) == 1 else torch.cat(indices, -1)
    order = scores.sort(descending=True).indices
    src, kept = order[..., :remove], order[..., remove:]
    width = BLOCK // 2
    dst = (src // width) * width + indices.gather(-1, src)
    return src.unsqueeze(-1), dst.unsqueeze(-1), kept.unsqueeze(-1)


def _compress_heads(k, v, capacity):
    count = k.new_ones((*k.shape[:-1], 1))
    step = 0
    while k.size(-2) > capacity:
        length = k.size(-2)
        recent = RECENT + (length - SINK - RECENT) % 2
        middle = slice(SINK, -recent)
        ratio = 0.8 - min(step, 3) * 0.2
        remove = min(length - capacity, int((length - SINK - recent) * ratio / 2))
        if remove <= 0:
            raise ValueError(f"CentroidKV cannot reach {capacity} entries with its protected windows and merge ratios")
        src, dst, kept = _match(k[..., middle, :], remove)
        weights = count[..., middle, :]
        even, odd = weights[..., ::2, :], weights[..., 1::2, :]
        mass = even.gather(-2, src)
        merged = odd.scatter_reduce(-2, dst, mass, reduce="sum")

        def merge(x):
            mid = x[..., middle, :]
            a, b = mid[..., ::2, :], mid[..., 1::2, :]
            # Write each region once. Materializing two arrays and concatenating
            # them copies the entire retained prefix on every round.
            result = x.new_empty(*x.shape[:-2], length - remove, x.size(-1))
            split = SINK + kept.size(-2)
            result[..., :SINK, :].copy_(x[..., :SINK, :])
            result[..., -recent:, :].copy_(x[..., -recent:, :])
            unmerged = result[..., SINK:split, :]
            torch.gather(a, -2, kept.expand_as(unmerged), out=unmerged)
            centers = result[..., split:-recent, :]
            source = a.gather(-2, src.expand(*src.shape[:-1], x.size(-1)))
            if step:
                source.mul_(mass)
                torch.mul(b, odd, out=centers)
            else:
                centers.copy_(b)  # Unit weights in the first round.
            centers.scatter_reduce_(-2, dst.expand_as(source), source, reduce="sum")
            centers.div_(merged)
            return result

        k, v = merge(k), merge(v)
        if k.size(-2) > capacity:
            count = torch.cat((count[..., :SINK, :], even.gather(-2, kept), merged, count[..., -recent:, :]), -2)
        step += 1
    return k, v


@torch.no_grad()
def compress(k: torch.Tensor, v: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress [1, KV heads, prompt length, head dim] once after full causal prefill."""
    if k.shape != v.shape or k.ndim != 4 or k.size(0) != 1 or capacity < 1:
        raise ValueError("Expected matching [1, heads, length, dim] K/V and positive capacity")
    if k.size(2) <= capacity:
        # A narrow view can be contiguous and still pin the entire prefill buffer.
        return k.clone(memory_format=torch.contiguous_format), v.clone(memory_format=torch.contiguous_format)
    # Limit transient work to about one million head-token pairs at a time.
    group = max(1, (1 << 20) // k.size(2))
    if k.size(1) <= group:
        return _compress_heads(k, v, capacity)
    out = (1, k.size(1), capacity, k.size(-1))
    keys, values = k.new_empty(out), v.new_empty(out)
    for i in range(0, k.size(1), group):
        heads = slice(i, i + group)
        keys[:, heads], values[:, heads] = _compress_heads(k[:, heads], v[:, heads], capacity)
    return keys, values
