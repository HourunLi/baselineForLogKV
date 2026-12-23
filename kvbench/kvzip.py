# SPDX-FileCopyrightText: Copyright (c) 2025 snu-mllab
# SPDX-License-Identifier: MIT
"""KVzip reconstruction and uniform eviction, adapted from snu-mllab/KVzip@5d84729."""

import math

import torch

CHUNK = 2000
OVERLAP = 8
QUERY_BLOCK = 256


def reconstruction(tokens: torch.Tensor, tokenizer) -> tuple[torch.Tensor, list[tuple[int, int, int, int]]]:
    """Return repeat IDs and (context start/end, repeat start/end) for independent replays."""
    if tokens.ndim == 2 and tokens.size(0) == 1:
        tokens = tokens[0]
    if tokens.ndim != 1 or not tokens.numel():
        raise ValueError("KVzip requires a single nonempty document")

    def encode(text):
        ids = tokenizer.encode(text, bos=False, eos=False)
        return torch.as_tensor(ids, dtype=tokens.dtype, device=tokens.device).flatten()

    first = encode("\n\nRepeat the previous context exactly.")
    rest = encode("\n\nRepeat the part of the previous context exactly, starting with ")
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
    keys = torch.cat((context_k_slice, repeat_k), dim=2).unsqueeze(2).transpose(-2, -1).contiguous()
    positions = torch.arange(q.size(-2), device=q.device)
    scores = q.new_zeros(batch, groups, length)
    for start in range(0, q.size(-2), QUERY_BLOCK):
        rows = slice(start, start + QUERY_BLOCK)
        logits = (q[..., rows, :] @ keys) / math.sqrt(dim)
        future = positions[None, :] > positions[rows, None]
        logits[..., length:].masked_fill_(future, torch.finfo(logits.dtype).min)
        probs = logits.softmax(dim=-1)  # Keep the original model precision, including BF16.
        scores = torch.maximum(scores, probs[..., :length].amax(dim=(-3, -2)))
        del logits, probs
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
