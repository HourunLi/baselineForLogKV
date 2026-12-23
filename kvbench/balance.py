"""Qwen3 inference with two rounds of BalanceKV's LongBench weighted walk."""

import math

import torch
from torch.nn import functional as F


EDGE = 32
BLOCK = 256
_MAX_BLOCKS = 4096  # at most 512 MiB per BF16 Gram matrix
_MAX_SCORES = 1 << 25


def retained(length: int) -> int:
    middle = max(0, length - 2 * EDGE)
    return length - middle + middle // 4


def _gather(x, indices):
    return x.gather(2, indices[..., None].expand(*indices.shape, x.size(-1)))


def _walk(k, v, draws):
    """Walk the 256 columns sequentially, in parallel across independent blocks."""
    batch, heads, n, dim = k.shape

    def blocks(x):
        if n % BLOCK:
            x = F.pad(x, (0, 0, 0, -n % BLOCK))
        return x.reshape(-1, BLOCK, dim)

    keys, values = blocks(k), blocks(v)
    keys = keys - keys.mean(1, keepdim=True)
    gram = torch.bmm(keys, keys.transpose(1, 2)).div_(math.sqrt(dim)).exp_()
    gram.mul_(torch.bmm(values, values.transpose(1, 2)).add_(1e-8).add_(0.025))
    draws = draws.reshape(-1, BLOCK)
    signs = torch.zeros_like(draws, dtype=torch.int16)
    signs[:, 0] = 1
    for i in range(1, min(n, BLOCK)):
        probability = 0.5 - 4 * (gram[:, i] * signs).sum(-1)
        signs[:, i] = torch.where(draws[:, i] < probability, 1, -1)
    return signs.view(batch, heads, -1)[..., :n]


def _halve(k, v, rng, indices=None, weights=None):
    batch, heads, length, _ = k.shape
    n = length if indices is None else indices.size(-1)
    count = math.ceil(n / BLOCK)
    # Draw once per round so workspace tiling cannot change the random stream.
    draws = torch.rand(batch, heads, count, BLOCK, generator=rng, device=k.device)
    step = max(1, _MAX_BLOCKS // (batch * heads))
    parts = []
    for start in range(0, count, step):
        span = slice(start * BLOCK, (start + step) * BLOCK)
        if indices is None:
            keys, values = k[:, :, span], v[:, :, span]
        else:
            ids = indices[..., span]
            keys = _gather(k, ids)
            values = _gather(v, ids) * weights[..., span, None]
        parts.append(_walk(keys, values, draws[:, :, start:start + step]))

    # Balance across the whole head, including its partial final block.
    signs = torch.cat(parts, dim=-1)

    def boundary(sign):
        total = (signs == sign).cumsum(-1, dtype=torch.int32)
        return (total == n // 2).int().argmax(-1, keepdim=True)

    cut = torch.maximum(boundary(-1), boundary(1))
    prefix = torch.arange(n, device=k.device) <= cut
    mass = torch.where(prefix, -2 * signs * signs.gather(-1, cut), 1)
    order = mass.argsort(dim=-1, descending=True, stable=True)[..., :n // 2]
    selected = mass.gather(-1, order)
    if indices is None:
        return order, selected
    return indices.gather(-1, order), selected * weights.gather(-1, order)


def compress(k: torch.Tensor, v: torch.Tensor, rng: torch.Generator):
    """Compress post-RoPE prompt KV. All subsequent KV entries are appended."""
    if k.size(2) <= 2 * EDGE:
        return k.clone(memory_format=torch.contiguous_format), v.clone(memory_format=torch.contiguous_format)
    middle = slice(EDGE, -EDGE)
    keys, values = k[:, :, middle], v[:, :, middle]
    if keys.size(2) >= 4:
        ids, mass = _halve(keys, values, rng, *_halve(keys, values, rng))
        keys = _gather(keys, ids)
        values = (_gather(values, ids) * (mass[..., None] / 4)).to(v.dtype)
    else:
        keys, values = keys[:, :, :0], values[:, :, :0]
    return (
        torch.cat((k[:, :, :EDGE], keys, k[:, :, -EDGE:]), 2),
        torch.cat((v[:, :, :EDGE], values, v[:, :, -EDGE:]), 2),
    )


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, prefill_kept: int):
    """Attend to compressed prompt and uncompressed continuation, including q's KV."""
    batch, heads, queries, dim = q.shape
    groups, length = k.shape[1:3]
    bias = q.new_zeros(length)
    if prefill_kept > 2 * EDGE:
        bias[EDGE:prefill_kept - EDGE] = math.log(4)
    # Fold GQA query heads into rows instead of replicating the long KV cache.
    output = torch.empty_like(q)
    step = max(1, _MAX_SCORES // (batch * heads * length))
    for start in range(0, queries, step):
        rows = q[:, :, start:start + step]
        chunk = rows.size(2)
        scores = rows.reshape(batch, groups, -1, dim) @ k.transpose(-1, -2)
        scores.div_(math.sqrt(dim)).add_(bias)
        if queries > 1:
            future = torch.ones(chunk, length, device=q.device, dtype=torch.bool)
            future.triu_(length - queries + start + 1)
            scores.view(batch, heads, chunk, length).masked_fill_(future, -torch.inf)
        result = scores.softmax(-1) @ v
        output[:, :, start:start + step] = result.view_as(rows)
    return output
