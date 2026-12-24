"""PyramidKV prompt-cache selection for Qwen3, ported from KVCache-Factory.

Source: https://github.com/Zefan-Cai/KVCache-Factory (MIT), ``pyramidkv/pyramidkv_utils.py``
``PyramidKVCluster.update_kv`` / ``_update_kv_kv_head`` and the runner defaults
(``window_size=8``, ``kernel_size=7``, ``pooling='maxpool'``, ``beta=20``).

Per layer, the last ``window_size`` prompt queries score every older key
(SnapKV observation window: causal softmax, summed over the window, 1-D
pooling); the top-``capacity`` older entries plus the window are kept. The
capacity follows a pyramid: lower layers keep more, upper layers less, with the
average close to ``max_capacity_prompt`` entries per layer (window included).

Streaming (``settings.streaming``): the model feeds the prompt in chunks; after every forward (a prompt chunk
or a decode step) the layer's entries are scored by the forward's last ``window_size`` queries (all of them
when fewer), pooled along the kept entries in position order, and the layer keeps its newest
``window_size`` entries plus the best ``stream_capacity(layer)`` older ones. Layer budgets are the pyramid of
an unbounded prompt, so a layer never holds more than its budget plus one chunk.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .options import GQA_SCORE_AGGS, POOLINGS, PyramidKVSettings


def reduce_group_scores(scores: torch.Tensor, groups: int, agg: str) -> torch.Tensor:
    """(B, H_q, ...) -> (B, H_kv, ...); query head h belongs to KV head h // groups."""
    if groups == 1:
        return scores
    grouped = scores.reshape(scores.size(0), scores.size(1) // groups, groups, *scores.shape[2:])
    if agg == "mean":
        return grouped.mean(dim=2)
    if agg == "max":
        return grouped.amax(dim=2)
    if agg == "sum":
        return grouped.sum(dim=2)
    raise ValueError(f"gqa_score_agg must be one of {GQA_SCORE_AGGS}, got {agg!r}")


def observation_window_scores(query_states: torch.Tensor, key_states: torch.Tensor, window_size: int,
                              kernel_size: int, pooling: str, agg: str) -> torch.Tensor:
    """Scores for the ``L - window_size`` older keys at the cache's head granularity.

    Grouped queries are matched to their KV head by reshaping, which equals
    KVCache-Factory's transient ``repeat_kv`` without materialising it.
    """
    B, H, _, D = query_states.shape
    H_kv, L = key_states.size(1), key_states.size(2)
    groups = H // H_kv
    window = query_states[:, :, -window_size:].reshape(B, H_kv, groups, window_size, D)
    attn = torch.matmul(window, key_states.unsqueeze(2).transpose(-1, -2)) / math.sqrt(D)
    attn = attn.reshape(B, H, window_size, L)
    mask = torch.full((window_size, window_size), torch.finfo(attn.dtype).min, device=attn.device)
    cond = torch.arange(window_size, device=attn.device)
    mask.masked_fill_(cond < (cond + 1).view(window_size, 1), 0)
    attn[:, :, :, -window_size:] += mask
    attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
    scores = reduce_group_scores(attn[:, :, :, :-window_size].sum(dim=-2), groups, agg)
    if pooling == "avgpool":
        return F.avg_pool1d(scores, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)
    if pooling == "maxpool":
        return F.max_pool1d(scores, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)
    raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")


def keep_topk(key_states: torch.Tensor, value_states: torch.Tensor, scores: torch.Tensor,
              capacity: int, window_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the top-``capacity`` older entries per head (position order) plus the window."""
    keep = _keep_indices(key_states, scores, capacity, window_size)
    return key_states.gather(2, keep), value_states.gather(2, keep)


def _keep_indices(key_states, scores, capacity, window_size):
    indices = scores.topk(capacity, dim=-1).indices.sort(dim=-1).values
    # Append the window to the indices to avoid copying both selected K/V tensors twice.
    length = key_states.size(2)
    recent = torch.arange(length - window_size, length, device=indices.device).expand(*indices.shape[:-1], -1)
    return torch.cat((indices, recent), dim=-1).unsqueeze(-1).expand(-1, -1, -1, key_states.size(-1))


def streaming_scores(query_states: torch.Tensor, key_states: torch.Tensor, older: int, kernel_size: int,
                     pooling: str, agg: str, hidden: torch.Tensor | None = None) -> torch.Tensor:
    """Attention of the last ``n`` query positions (theirs at the end of the ``L`` entries, causal), summed
    over those queries, for the first ``older`` entries, then pooled along them as KVCache-Factory does."""
    B, H, n, D = query_states.shape
    H_kv, L = key_states.size(1), key_states.size(2)
    groups = H // H_kv
    queries = query_states.reshape(B, H_kv, groups, n, D)
    attn = torch.matmul(queries, key_states.unsqueeze(2).transpose(-1, -2)).div_(math.sqrt(D))
    attn = attn.reshape(B, H, n, L)
    # Only keys in the observation window can be ahead of a query.
    if n > 1:
        if hidden is None:
            hidden = torch.ones(n, n, dtype=torch.bool, device=attn.device).triu_(1)
        attn[..., -n:].masked_fill_(hidden, torch.finfo(attn.dtype).min)
    attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
    scores = reduce_group_scores(attn[..., :older].sum(dim=-2), groups, agg)
    if pooling == "avgpool":
        return F.avg_pool1d(scores, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)
    if pooling == "maxpool":
        return F.max_pool1d(scores, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)
    raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")


class PyramidKVCompressor(PyramidKVSettings):
    """PyramidKV settings and layer budgets (see :class:`PyramidKVSettings`) plus prompt compression."""

    def compress(self, layer_idx: int, query_states: torch.Tensor, key_states: torch.Tensor,
                 value_states: torch.Tensor):
        """Return ``(keys, values, num_selected, num_recent)`` for the prefilled prompt."""
        q_len = key_states.size(2)
        capacity = self.layer_capacity(layer_idx, q_len)
        if capacity is None:
            recent = min(q_len, self.window_size)
            return key_states, value_states, q_len - recent, recent
        scores = observation_window_scores(query_states, key_states, self.window_size,
                                           self.kernel_size, self.pooling, self.gqa_score_agg)
        keys, values = keep_topk(key_states, value_states, scores, capacity, self.window_size)
        return keys, values, capacity, self.window_size

    def stream_evict(self, layer_idx: int, query_states: torch.Tensor, key_states: torch.Tensor,
                     value_states: torch.Tensor):
        """Keys and values a streaming layer keeps after a forward, or None while it is within budget."""
        keep = self.stream_indices(layer_idx, query_states, key_states)
        if keep is None:
            return None
        return key_states.gather(2, keep), value_states.gather(2, keep)

    def stream_indices(self, layer_idx: int, query_states: torch.Tensor, key_states: torch.Tensor):
        """The same sorted indices for either allocating or direct-to-cache gathers."""
        capacity = self.stream_capacity(layer_idx)
        if key_states.size(2) <= capacity + self.window_size:
            return None
        observed = query_states[:, :, -min(self.window_size, query_states.size(2)):]
        older = key_states.size(2) - self.window_size
        # Softmax promotes scores to FP32. Batch independent KV heads to bound
        # the transient score tensor on long contexts without splitting the key axis.
        groups = observed.size(1) // key_states.size(1)
        elements_per_head = observed.size(0) * groups * observed.size(2) * key_states.size(2)
        heads_per_batch = max(1, (8 * 1024**2) // elements_per_head)
        # All head batches use the same small causal mask.
        n = observed.size(2)
        hidden = torch.ones(n, n, dtype=torch.bool, device=observed.device).triu_(1) if n > 1 else None
        batches = []
        for start in range(0, key_states.size(1), heads_per_batch):
            end = start + heads_per_batch
            batches.append(streaming_scores(
                observed[:, start * groups:end * groups], key_states[:, start:end],
                older, self.kernel_size, self.pooling, self.gqa_score_agg, hidden))
        scores = batches[0] if len(batches) == 1 else torch.cat(batches, dim=1)
        return _keep_indices(key_states, scores, capacity, self.window_size)
