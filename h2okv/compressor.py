"""H2O (Heavy-Hitter Oracle) KV eviction for Qwen3, ported from KVCache-Factory.

Prompt compression follows https://github.com/Zefan-Cai/KVCache-Factory (MIT),
``pyramidkv/pyramidkv_utils.py`` ``H2OKVCluster.update_kv`` / ``_update_kv_kv_head``:
each older key is scored by the attention it receives, summed over every prompt
query (causal softmax); the top ``max_capacity_prompt - window_size`` older
entries plus the last ``window_size`` tokens are kept. KVCache-Factory's runner
uses ``window_size=8`` for H2O.

Two implementation choices for 32K prompts on Qwen3:
* the column sums are computed in query chunks, so the full L x L attention
  matrix is never materialised (KVCache-Factory builds it at once);
* the sums accumulate in fp32 rather than in the model dtype.

``decode_evict=True`` adds the decode-time policy of the original H2O real-drop
cache (FMInference/H2O): accumulated scores keep growing with each new query and,
once the cache exceeds the budget, the lowest-scoring entries outside the recent
window are evicted so the cache stays at ``max_capacity_prompt``. KVCache-Factory
(the default here) compresses only once, after prefill.

``streaming=True`` applies that policy from the first prompt chunk on: the model feeds the prompt in chunks
(``prefill_chunk_size``), every chunk attends to the kept entries plus itself, adds its attention to the
scores and evicts back to the budget, so no forward ever holds more than the budget plus one chunk.
"""

from __future__ import annotations

import math
import warnings
from functools import cache

import torch
import torch.nn.functional as F

from .options import GQA_SCORE_AGGS, H2OSettings


@cache
def _fused_scores(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 0):
        return None
    try:
        from .fused_scores import normalize_and_sum, probe
        probe(device)
    except (MemoryError, torch.cuda.OutOfMemoryError):
        raise
    except Exception as exc:
        warnings.warn(f"H2O Triton probe failed on {device} ({exc}). Using grouped PyTorch.", RuntimeWarning)
        return None
    return normalize_and_sum


def score_backend(device: torch.device) -> str:
    """Scoring backend for the BF16, head_dim=128 inference protocol."""
    return "triton_sm80" if _fused_scores(device) else "torch_grouped"


def reduce_group_scores(scores: torch.Tensor, groups: int, agg: str) -> torch.Tensor:
    """(B, H_kv, groups, ...) -> (B, H_kv, ...); query head h belongs to KV head h // groups."""
    if groups == 1:
        return scores.squeeze(2)
    if agg == "mean":
        return scores.mean(dim=2)
    if agg == "max":
        return scores.amax(dim=2)
    if agg == "sum":
        return scores.sum(dim=2)
    raise ValueError(f"gqa_score_agg must be one of {GQA_SCORE_AGGS}, got {agg!r}")


def accumulated_attention(query_states: torch.Tensor, key_states: torch.Tensor, agg: str,
                          chunk_size: int = 512) -> torch.Tensor:
    """Σ over causal prompt queries of softmax(q·k / sqrt(d)), per stored head: (B, H_store, L) in fp32.

    Grouped queries are matched to their KV head by reshaping (equal to a transient ``repeat_kv``).
    """
    B, H, L, D = query_states.shape
    H_kv = key_states.size(1)
    groups = H // H_kv
    keys_t = key_states.flatten(0, 1).transpose(1, 2)
    total = torch.zeros(B, H_kv, groups, L, dtype=torch.float32, device=query_states.device)
    positions = torch.arange(L, device=query_states.device)
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        queries = query_states[:, :, start:end].reshape(B * H_kv, groups * (end - start), D)
        scores = torch.bmm(queries, keys_t[..., :end]).view(B, H_kv, groups, end - start, end)
        scores.div_(math.sqrt(D))
        future = positions[:end].view(1, end) > positions[start:end].view(end - start, 1)
        scores.masked_fill_(future, torch.finfo(scores.dtype).min)
        total[..., :end] += F.softmax(scores, dim=-1, dtype=torch.float32).sum(dim=-2)
    return reduce_group_scores(total, groups, agg)


def attention_with_scores(query_states: torch.Tensor, key_states: torch.Tensor, value_states: torch.Tensor,
                          agg: str, chunk_size: int | None = None, *,
                          need_output: bool = True) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Explicit attention of the last ``T`` positions over the cache, also returning Σ_queries probabilities.

    Queries are taken ``chunk_size`` at a time (all at once when None), so a long prompt chunk never
    materialises its whole T x L probability matrix. For unused final-layer rows, only the
    column sums are needed to keep the exact same H2O history.
    """
    B, H, T, D = query_states.shape
    H_kv, L = key_states.size(1), key_states.size(2)
    groups = H // H_kv
    # Fold grouped heads into the query dimension. Never broadcast/copy the cache per query head.
    keys_t = key_states.flatten(0, 1).transpose(1, 2)
    values = value_states.flatten(0, 1) if need_output else None
    fused = (_fused_scores(query_states.device)
             if D == 128 and query_states.dtype == torch.bfloat16 and not query_states.requires_grad
             and not key_states.requires_grad else None)
    step = T if chunk_size is None else chunk_size
    outputs, total = [], None
    for start in range(0, T, step):
        end = min(start + step, T)
        rows = end - start
        queries = query_states[:, :, start:end].reshape(B * H_kv, groups * rows, D)
        scores = torch.bmm(queries, keys_t).view(B * H, rows, L)
        offset = L - T + start
        if fused is not None:
            summed = fused(scores, offset)  # overwrites BF16 logits with BF16 probabilities
        else:
            scores.div_(math.sqrt(D))
            # All cached columns and the first new key are visible to every row.
            if offset + 1 < L:
                tail = scores[..., offset + 1:]
                future = torch.ones(rows, tail.size(-1), dtype=torch.bool, device=scores.device).triu_()
                tail.masked_fill_(future, torch.finfo(scores.dtype).min)
                del tail, future
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)
            summed = probs.sum(dim=-2)
            if need_output:
                scores = probs.to(value_states.dtype)
            del probs
        if need_output:
            output = torch.bmm(scores.view(B * H_kv, groups * rows, L), values)
            outputs.append(output.view(B, H, rows, D))
        del scores
        total = summed if total is None else total.add_(summed)
    output = None
    if need_output:
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
    return output, reduce_group_scores(total.view(B, H_kv, groups, L), groups, agg)


def heavy_indices(scores: torch.Tensor, capacity: int, window_size: int) -> torch.Tensor:
    older = scores[..., :scores.size(-1) - window_size]
    return older.topk(capacity, dim=-1).indices.sort(dim=-1).values


def keep_heavy_hitters(scores: torch.Tensor, capacity: int, window_size: int, *tensors: torch.Tensor):
    """Keep the top-``capacity`` older entries per head (position order) plus the last ``window_size``."""
    length = scores.size(-1)
    indices = heavy_indices(scores, capacity, window_size)
    recent = torch.arange(length - window_size, length, device=scores.device).expand(*indices.shape[:-1], -1)
    keep = torch.cat((indices, recent), dim=-1)
    out = []
    for tensor in tensors:
        index = keep if tensor.dim() == 3 else keep.unsqueeze(-1).expand(-1, -1, -1, tensor.size(-1))
        out.append(tensor.gather(dim=2, index=index))
    return out


class H2OCompressor(H2OSettings):
    """H2O settings (validated in :class:`H2OSettings`) plus prompt compression and decode eviction."""

    def compress(self, layer_idx: int, query_states: torch.Tensor, key_states: torch.Tensor,
                 value_states: torch.Tensor):
        """Return ``(keys, values, num_selected, num_recent, scores)``; ``scores`` only with decode eviction."""
        q_len = key_states.size(2)
        if q_len < self.max_capacity_prompt:
            recent = min(q_len, self.window_size)
            scores = (accumulated_attention(query_states, key_states, self.gqa_score_agg, self.score_chunk_size)
                      if self.decode_evict else None)
            return key_states, value_states, q_len - recent, recent, scores
        scores = accumulated_attention(query_states, key_states, self.gqa_score_agg, self.score_chunk_size)
        capacity = self.max_capacity_prompt - self.window_size
        keys, values, kept_scores = keep_heavy_hitters(scores, capacity, self.window_size,
                                                       key_states, value_states, scores)
        return keys, values, capacity, self.window_size, kept_scores if self.decode_evict else None

    def evict(self, scores: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
        """Decode-time H2O: shrink back to the budget, keeping the recent window and the heaviest older entries."""
        if scores.size(-1) <= self.max_capacity_prompt:
            return None
        return keep_heavy_hitters(scores, self.max_capacity_prompt - self.window_size, self.window_size,
                                  keys, values, scores)
