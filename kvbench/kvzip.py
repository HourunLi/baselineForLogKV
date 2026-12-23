# SPDX-FileCopyrightText: Copyright (c) 2025 snu-mllab
# SPDX-License-Identifier: MIT
"""KVzip reconstruction and uniform eviction, adapted from snu-mllab/KVzip@5d84729."""

import math
from functools import lru_cache

import torch

CHUNK = 2000
OVERLAP = 8
QUERY_BLOCK = 256


@lru_cache(maxsize=1)
def _prompts(tokenizer, dtype, device):
    """Keep only the two constant reconstruction prefixes for the active tokenizer."""
    def encode(text):
        ids = tokenizer.encode(text, bos=False, eos=False)
        return torch.as_tensor(ids, dtype=dtype, device=device).flatten()

    return (encode("\n\nRepeat the previous context exactly."),
            encode("\n\nRepeat the part of the previous context exactly, starting with "))


def reconstruction(tokens: torch.Tensor, tokenizer) -> tuple[torch.Tensor, list[tuple[int, int, int, int]]]:
    """Return repeat IDs and (context start/end, repeat start/end) for independent replays."""
    if tokens.ndim == 2 and tokens.size(0) == 1:
        tokens = tokens[0]
    if tokens.ndim != 1 or not tokens.numel():
        raise ValueError("KVzip requires a single nonempty document")

    first, rest = _prompts(tokenizer, tokens.dtype, tokens.device)
    parts, spans = [], []
    i = 0
    for a in range(0, tokens.numel(), CHUNK):
        b = min(a + CHUNK, tokens.numel())
        if a:
            parts.extend((rest, tokens[a - OVERLAP:a]))
            prefix = rest.numel() + OVERLAP
        else:
            parts.append(first)
            prefix = first.numel()
        parts.append(tokens[a:b])
        j = i + prefix + b - a
        spans.append((a, b, i, j))
        i = j
    return torch.cat(parts), spans


@torch.no_grad()
def importance(q: torch.Tensor, context_k_slice: torch.Tensor, repeat_k: torch.Tensor) -> torch.Tensor:
    """Score a document chunk using the post-RoPE queries of its entire replay prompt and copy."""
    batch, groups, length, dim = context_k_slice.shape
    q = q.unflatten(1, (groups, -1))
    keys = torch.cat((context_k_slice, repeat_k), dim=2).transpose(-2, -1)
    # On CPU, grouping BF16 rows removes the repeated K broadcast. Keep the original
    # GEMM geometry on CUDA and for FP32, including the final partial tile.
    group_rows = q.device.type == "cpu" and q.dtype == torch.bfloat16
    if not group_rows:
        keys = keys.unsqueeze(2).expand(-1, -1, q.size(2), -1, -1).contiguous()
    positions = torch.arange(min(QUERY_BLOCK, q.size(-2)), device=q.device)
    future = positions[None, :] > positions[:, None]
    invalid = torch.finfo(q.dtype).min
    scores = q.new_zeros(batch, groups, length)
    for start in range(0, q.size(-2), QUERY_BLOCK):
        chunk = q[..., start:start + QUERY_BLOCK, :]
        rows = chunk.size(-2)
        logits = (chunk.flatten(2, 3) if group_rows else chunk) @ keys
        logits = logits.view(batch, groups, -1, rows, keys.size(-1))
        logits.div_(math.sqrt(dim))
        # Earlier replay keys are visible, and all keys beyond this tile are future.
        offset = length + start
        logits[..., offset:offset + rows].masked_fill_(future[:rows, :rows], invalid)
        if offset + rows < keys.size(-1):
            logits[..., offset + rows:].fill_(invalid)
        torch.softmax(logits, -1, out=logits)
        torch.maximum(scores, logits[..., :length].amax(dim=(-3, -2)), out=scores)
        del logits
    return scores


@torch.no_grad()
def evict(k: torch.Tensor, v: torch.Tensor, scores: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Physically retain top-k entries per head in their original chronological order."""
    if capacity < 1 or k.shape != v.shape or k.shape[:-1] != scores.shape:
        raise ValueError("KVzip needs a positive capacity and one score per K/V entry")
    if capacity >= k.size(-2):
        return k.clone(memory_format=torch.contiguous_format), v.clone(memory_format=torch.contiguous_format)
    kept = scores.topk(capacity, dim=-1).indices.sort(dim=-1).values
    index = kept.unsqueeze(-1).expand(*kept.shape, k.size(-1))
    return k.gather(-2, index), v.gather(-2, index)
