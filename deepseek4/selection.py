"""Exact CSA top-k, with earlier blocks winning ties."""

import torch


def _tile_topk(score, k):
    n = score.size(-1)
    if n <= k:
        return score.argsort(dim=-1, descending=True, stable=True)

    # IEEE FP32 is sign-magnitude. Map negative bit patterns to negative ranks,
    # mapping both signed zeros to rank 0, without rounding nearby scores.
    bits = score.view(torch.int32)
    rank = torch.where(bits < 0, -(1 << 31) - bits, bits)
    # rank * n + (n - 1 - id) is unique and fits in int64.
    earlier = torch.arange(n - 1, -1, -1, dtype=torch.int64, device=score.device)
    return torch.add(earlier, rank, alpha=n).topk(k).indices


def stable_topk(score, k):
    """Return the first k indices of a stable descending sort of FP32 CSA scores."""
    # Bound key storage and avoid CUDA topk falling back to a full sort on long decode rows.
    tile = 65536
    if score.size(-1) <= tile:
        return _tile_topk(score, k)
    parts = [_tile_topk(s, k) + i * tile for i, s in enumerate(score.split(tile, -1))]
    # Each tile is already tie-stable, and earlier tiles come first.
    ids = torch.cat(parts, -1)
    order = score.gather(-1, ids).argsort(dim=-1, descending=True, stable=True)
    return ids.gather(-1, order[..., :k])
