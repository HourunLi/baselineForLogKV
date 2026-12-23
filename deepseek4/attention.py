"""V4-Flash shared KV attention. See docs/DEEPSEEK4.md."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .selection import stable_topk


@dataclass(frozen=True)
class Geometry:
    width: int = 4096
    heads: int = 64
    dim: int = 512
    rotary: int = 64
    q_rank: int = 1024
    groups: int = 8
    o_rank: int = 1024
    index_heads: int = 64
    index_dim: int = 128
    topk: int = 512
    window: int = 128


TRAIN_QUERY_TILE = 2048
LAYOUT = (0, 0) + (4, 128) * 17


def _frequencies(d, device, theta, factor):
    exponent = torch.arange(0, d, 2, device=device, dtype=torch.float32) / d
    freq = theta**-exponent
    if factor > 1:

        def cutoff(beta):
            return d * math.log(32768 / (2 * math.pi * beta)) / (2 * math.log(theta))

        low, high = max(0, math.floor(cutoff(32))), min(d - 1, math.ceil(cutoff(1)))
        ramp = ((exponent * d / 2 - low) / max(high - low, 0.001)).clamp(0, 1)
        freq = freq * (1 - ramp + ramp / factor)
    return freq


class RotaryTable:
    """Share one bounded page per (theta, YaRN factor) across inference layers."""

    def __init__(self, dim, device, theta, factor):
        self.freq = _frequencies(dim, device, theta, factor)
        self.first = self.end = 0

    def get(self, start, length, stride):
        end = start + (length - 1) * stride + 1
        if start < self.first or end > self.end:
            # An unfinished HCA block can start up to 127 positions before the chunk.
            self.first = start // 128 * 128
            self.end = max(self.first + 2048, end)
            pos = torch.arange(self.first, self.end, device=self.freq.device, dtype=torch.float32)
            angle = pos[:, None] * self.freq
            self.cos, self.sin = angle.cos(), angle.sin()
        rows = slice(start - self.first, end - self.first, stride)
        return self.cos[rows], self.sin[rows]


def rotate(x, positions, theta, factor, inverse=False, table=None, start=None, stride=1):
    """Interleaved partial RoPE; the evaluation pass supplies its YaRN factor."""
    d = x.shape[-1]
    if table is None or start is None:
        angle = positions.float()[:, None] * _frequencies(d, x.device, theta, factor)
        cos, sin = angle.cos(), angle.sin()
    else:
        cos, sin = table.get(start, positions.numel(), stride)
    shape = [1, positions.numel()] + [1] * (x.ndim - 3) + [d // 2]
    cos, sin = cos.view(shape), sin.view(shape)
    if inverse:
        sin = -sin
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(x.dtype)


class Compressor(nn.Module):
    def __init__(self, g, ratio, dim):
        super().__init__()
        self.ratio, self.dim = ratio, dim
        channels = dim * (2 if ratio == 4 else 1)
        self.payload = nn.Linear(g.width, channels, bias=False)
        self.gate = nn.Linear(g.width, channels, bias=False)
        self.phase = nn.Parameter(torch.zeros(ratio, channels))
        self.norm = nn.RMSNorm(dim, eps=1e-6)

    def forward(self, blocks, previous):
        # blocks: [B, closed blocks, stride, width]. The previous block's
        # first channel bank overlaps the current block's second bank for CSA.
        def project(layer, bias=False):
            v = layer(blocks).float()
            if bias:
                v = v + self.phase
            if self.ratio != 4:
                return v
            left, right = v.split(self.dim, -1)
            if previous is None:
                first = torch.full_like(left[:, :1], -torch.inf if bias else 0)
            else:
                first = layer(previous[:, None]).float()[..., : self.dim]
                if bias:
                    first = first + self.phase[..., : self.dim]
            return torch.cat((torch.cat((first, left[:, :-1]), 1), right), 2)

        pooled = (project(self.payload) * project(self.gate, True).softmax(2)).sum(2)
        return self.norm(pooled.to(blocks.dtype))


class Cache(nn.Module):
    """Fixed storage; valid prefixes tracked by position, reset without reallocating."""

    def __init__(self, g, ratio, capacity, batch, device, dtype):
        super().__init__()

        def buffer(name, length, width):
            self.register_buffer(
                name, torch.empty(batch, length, width, device=device, dtype=dtype), persistent=False
            )

        buffer("local", min(g.window, capacity), g.dim)
        if ratio:
            buffer("pool", capacity // ratio, g.dim)
            buffer("tail", ratio * (2 if ratio == 4 else 1), g.width)
        if ratio == 4:
            buffer("keys", capacity // ratio, g.index_dim)
        self.pos = 0
        self.capacity = capacity


class Attention(nn.Module):
    def __init__(self, g, ratio, factor=1):
        super().__init__()
        self.g, self.ratio = g, ratio
        self.theta, self.factor = (160000, factor) if ratio else (10000, 1)
        self.qa = nn.Linear(g.width, g.q_rank, bias=False)
        self.q_norm = nn.RMSNorm(g.q_rank, eps=1e-6)
        self.qb = nn.Linear(g.q_rank, g.heads * g.dim, bias=False)
        self.kv = nn.Linear(g.width, g.dim, bias=False)
        self.kv_norm = nn.RMSNorm(g.dim, eps=1e-6)
        group_width = g.heads * g.dim // g.groups
        self.oa = nn.Parameter(torch.empty(g.groups, g.o_rank, group_width))
        nn.init.normal_(self.oa, std=group_width**-0.5)
        self.ob = nn.Linear(g.groups * g.o_rank, g.width, bias=False)
        self.sink = nn.Parameter(torch.zeros(g.heads))
        if ratio:
            self.compressor = Compressor(g, ratio, g.dim)
        if ratio == 4:
            self.index_compressor = Compressor(g, ratio, g.index_dim)
            self.iq = nn.Linear(g.q_rank, g.index_heads * g.index_dim, bias=False)
            self.iw = nn.Linear(g.width, g.index_heads, bias=False)
        self.kv_cache = None
        self.rotary = self.flashmla = self.sparse_attention = None

    def rope(self, x, pos, inverse=False, *, start=None, stride=1):
        d = self.g.rotary
        rotated = rotate(x[..., -d:], pos, self.theta, self.factor, inverse, self.rotary, start, stride)
        return torch.cat((x[..., :-d], rotated), -1)

    def compress(self, x, start, cache):
        ratio = self.ratio
        first, last = start // ratio, (start + x.size(1)) // ratio
        rem = start % ratio
        overlap = ratio if ratio == 4 and first else 0
        tail = x if cache is None else torch.cat((cache.tail[:, : overlap + rem], x), 1)
        complete = last - first
        pool = keys = None
        if complete:
            blocks = tail[:, overlap : overlap + complete * ratio].unflatten(1, (complete, ratio))
            previous = tail[:, :overlap] if overlap else None
            anchors = torch.arange(first, last, device=x.device) * ratio
            pool = self.rope(self.compressor(blocks, previous), anchors, start=first * ratio, stride=ratio)
            if ratio == 4:
                keys = self.rope(self.index_compressor(blocks, previous), anchors, start=first * ratio, stride=ratio)
        if cache is not None:
            keep = (start + x.size(1)) % ratio + (ratio if ratio == 4 and last else 0)
            if keep:
                cache.tail[:, :keep].copy_(tail[:, -keep:])
            if complete:
                cache.pool[:, first:last].copy_(pool)
                if ratio == 4:
                    cache.keys[:, first:last].copy_(keys)
            pool = cache.pool[:, :last]
            keys = cache.keys[:, :last] if ratio == 4 else None
        return pool, keys

    def index(self, qr, x, keys, visible, *, start=None):
        g = self.g
        pos, limits = visible
        iq = self.rope(self.iq(qr).unflatten(-1, (g.index_heads, g.index_dim)), pos, start=start)
        weights = self.iw(x) * (g.index_dim * g.index_heads) ** -0.5

        def score_tile(query, tile, weight):
            raw = torch.einsum("bqhd,bkd->bqhk", query, tile)
            return torch.einsum("bqhk,bqh->bqk", raw.relu() if self.training else raw.relu_(), weight)

        if self.training:
            score = torch.cat([score_tile(iq, t, weights).float() for t in keys.split(2048, 1)], -1)
            valid = torch.arange(keys.size(1), device=x.device) < limits[:, None]
            score = score.masked_fill(~valid, -torch.inf)
            return score, score.argsort(dim=-1, descending=True, stable=True)[..., : g.topk], valid

        # Project once per prefill chunk but keep at most 64 rows of full-history scores.
        from .index_score import fused_index_score

        selected = []
        columns = torch.arange(keys.size(1), device=x.device)
        for off in range(0, x.size(1), 64):
            end = min(off + 64, x.size(1))
            count = keys.size(1)
            if start is not None:
                count = min(count, max(g.topk, (start + end) // self.ratio))
            query, w = iq[:, off:end], weights[:, off:end]
            score = fused_index_score(query, keys[:, :count], w)
            if score is None:
                score = torch.empty((*query.shape[:2], count), device=x.device, dtype=torch.float32)
                for i in range(0, count, 8192):
                    src = keys[:, i:min(i + 8192, count)]
                    score[..., i:i + 8192].copy_(score_tile(query, src, w))
            score.masked_fill_(columns[:count] >= limits[off:end, None], -torch.inf)
            selected.append(stable_topk(score, g.topk))
            del score
        return None, selected[0] if len(selected) == 1 else torch.cat(selected, 1), None

    def _torch_attention(self, q, local, loc, pool, limits, index_ids, scores):
        """CPT and portable BF16 path. Local, compressed and sink logits share one softmax."""
        g = self.g
        values = local[:, loc.clamp_min(0)]
        valid = (loc >= 0)[None].expand(q.size(0), -1, -1)
        if pool is not None:
            if index_ids is not None:
                batch = torch.arange(q.size(0), device=q.device)[:, None, None]
                history = pool[batch, index_ids]
                usable = index_ids < limits[None, :, None]
            else:
                history = pool[:, None].expand(-1, q.size(1), -1, -1)
                usable = (torch.arange(pool.size(1), device=q.device) < limits[:, None])[None].expand(
                    q.size(0), -1, -1
                )
            valid = torch.cat((valid, usable), -1)
            values = torch.cat((values, history), 2)
        logits = torch.einsum("bqhd,bqkd->bqhk", q, values).float() * g.dim**-0.5
        logits = logits.masked_fill(~valid[:, :, None], -torch.inf)
        sink = self.sink.float().expand(*logits.shape[:-2], -1)[..., None]
        probs = torch.cat((logits, sink), -1).softmax(-1)[..., :-1]
        loss = q.new_zeros((), dtype=torch.float32) if self.training else None
        if self.training and scores is not None:
            # Detached attention mass teaches the discrete indexer; invalid early
            # rows have zero target mass. Normalize over all eligible candidates.
            target = probs[..., -index_ids.size(-1) :].detach().sum(-2)
            target = target / target.sum(-1, keepdim=True).clamp_min(1e-10)
            logp = scores.nan_to_num(neginf=-1e9).log_softmax(-1).gather(-1, index_ids)
            loss = -(target * logp).sum(-1).sum()
        out = torch.einsum("bqhk,bqkd->bqhd", probs.to(values.dtype), values)
        return out, loss

    def _sparse_prefill(self, q, local, loc, pool, limits, index_ids):
        # FlashMLA gathers local and compressed rows from a single shared K=V bank.
        indices = loc.clamp_min(-1).to(torch.int32)[None]
        if pool is not None:
            if index_ids is None:
                history = torch.arange(pool.size(1), device=q.device, dtype=torch.int32)
            else:
                history = index_ids.to(torch.int32)
            visible = history < limits[None, :, None]
            history = torch.where(visible, history + local.size(1), -1)
            indices = torch.cat((indices, history), -1)
            local = torch.cat((local, pool), 1)
        return self.flashmla(q, local, indices, self.sink)

    def attend(self, x, qr, pos, local, local_start, pool, keys, *, start=None):
        g = self.g
        q = self.qb(qr).unflatten(-1, (g.heads, g.dim))
        q = self.rope(F.rms_norm(q, (g.dim,), eps=1e-6), pos, start=start)
        scores = index_ids = limits = None
        if pool is not None:
            limits = (pos + 1) // self.ratio
            if self.ratio == 4:
                scores, index_ids, _ = self.index(qr, x, keys, (pos, limits), start=start)

        fused = self.sparse_attention is not None and not self.training and x.size(0) == 1
        if not fused:
            loc = (pos - local_start)[:, None] - torch.arange(min(g.window, local.size(1)), device=x.device).flip(0)
        if fused:
            out = self.sparse_attention(
                q, local, pool, index_ids.int() if index_ids is not None else None,
                limits.int() if limits is not None else None, self.sink.float(),
            )
            loss = None
        elif self.training:
            out, loss = self._torch_attention(q, local, loc, pool, limits, index_ids, scores)
        elif self.flashmla is not None and x.size(0) == 1 and x.size(1) > 1:
            out = self._sparse_prefill(q, local, loc, pool, limits, index_ids)
            loss = None
        else:
            # Tile only the attention workspace, never the large Q/O projections.
            tile = 16 if self.ratio == 128 else 64
            parts = []
            for off in range(0, q.size(1), tile):
                end = min(off + tile, q.size(1))
                rows = slice(off, end)
                count = (start + end) // self.ratio if pool is not None else 0
                part, loss = self._torch_attention(
                    q[:, rows], local, loc[rows], pool[:, :count] if count else None,
                    limits[rows] if count else None, index_ids[:, rows, :count] if index_ids is not None else None,
                    None,
                )
                parts.append(part)
            out = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
        out = self.rope(out, pos, inverse=True, start=start).reshape(*x.shape[:2], g.groups, -1)
        return self.ob(torch.einsum("bqgd,grd->bqgr", out, self.oa).flatten(2)), loss

    def forward(self, x, start=0, cached=False):
        g, cache = self.g, self.kv_cache if cached else None
        if cached and (cache is None or start != cache.pos or start + x.size(1) > cache.capacity):
            raise ValueError("KV writes must be contiguous and fit the configured window")
        pos = torch.arange(start, start + x.size(1), device=x.device)
        kv = self.rope(self.kv_norm(self.kv(x)), pos, start=start)
        recent = min(start, g.window)
        local = torch.cat((cache.local[:, :recent], kv), 1) if recent else kv
        if cache is not None:
            n = min(g.window, local.size(1))
            cache.local[:, :n].copy_(local[:, -n:])
        pool, keys = self.compress(x, start, cache) if self.ratio else (None, None)
        if not self.training:
            qr = self.q_norm(self.qa(x))
            if pool is not None and pool.size(1) == 0:
                pool = keys = None
            result = self.attend(x, qr, pos, local, start - recent, pool, keys, start=start)
            if cache is not None:
                cache.pos = start + x.size(1)
            return result

        parts, losses = [], []
        tile = TRAIN_QUERY_TILE
        chunks = x.split(tile, dim=1)
        queries = self.q_norm(self.qa(x)).split(tile, dim=1)
        for i, (part, qr) in enumerate(zip(chunks, queries)):
            off = i * tile
            end = start + off + part.size(1)
            count = end // self.ratio if self.ratio else 0
            args = (
                part,
                qr,
                pos[off : off + tile],
                local,
                start - recent,
                pool[:, :count] if count else None,
                keys[:, :count] if keys is not None else None,
            )
            # Bound the layer backward replay at 32K: discard each tile's
            # index scores and gathered history as soon as it has run.
            out, loss = checkpoint(self.attend, *args, use_reentrant=False, preserve_rng_state=False)
            parts.append(out)
            losses.append(loss)
        if cache is not None:
            cache.pos = start + x.size(1)
        return torch.cat(parts, 1), torch.stack(losses).sum() / (x.size(0) * x.size(1))
