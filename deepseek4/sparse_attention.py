"""SM80 inference for V4's shared BF16 K=V, with one softmax including the sink."""

from functools import cache
from subprocess import CalledProcessError
import warnings

import torch

from .index_score import triton

if triton is not None:
    import triton.language as tl
    from triton.errors import TritonError

    @triton.jit
    def _attention(Q, LOCAL, POOL, IDS, LIMITS, SINK, OUT, STATS, PREFIX, K,
                   HEADS: tl.constexpr, BLOCK: tl.constexpr):
        # One query, several heads sharing the same 512-wide KV tile.
        groups: tl.constexpr = 64 // HEADS
        t = tl.program_id(0) // groups
        part = tl.program_id(2)
        parts = tl.num_programs(2)
        h = tl.program_id(0) % groups * HEADS + tl.arange(0, HEADS)
        d = tl.arange(0, 512)
        offset = (t.to(tl.int64) * 64 + h[:, None]) * 512 + d[None, :]
        q = tl.load(Q + offset)
        # The sink contributes mass but no value. Count it once across decode splits.
        m = tl.load(SINK + h)
        denom = tl.full((HEADS,), 1.0, tl.float32) * (part == 0)
        acc = tl.zeros((HEADS, 512), tl.float32)
        if LIMITS is not None:
            visible = tl.load(LIMITS + t)
        else:
            visible = 0
        if IDS is not None:
            n = K
        else:
            n = visible
        for start in range(part * BLOCK, 128 + n, parts * BLOCK):
            col = start + tl.arange(0, BLOCK)
            if start < 128:
                # The local bank ends with this chunk. Only its prefix through t is visible.
                row = PREFIX + t + 1 - 128 + col
                valid = row >= 0
                bank = LOCAL
            else:
                col = col - 128
                if IDS is not None:
                    row = tl.load(IDS + t * K + col, col < K, -1)
                else:
                    row = col
                valid = (row >= 0) & (row < visible)
                bank = POOL
            kv = tl.load(bank + row[:, None] * 512 + d[None, :], valid[:, None], 0.0)
            dot = tl.dot(q, tl.trans(kv)).to(tl.bfloat16).to(tl.float32)
            logits = tl.where(valid[None, :], dot * (512.0 ** -0.5), -float("inf"))
            next_m = tl.maximum(m, tl.max(logits, 1))
            alpha = tl.exp(m - next_m)
            p = tl.exp(logits - next_m[:, None])
            denom = denom * alpha + tl.sum(p, 1)
            acc = tl.dot(p.to(tl.bfloat16), kv, acc * alpha[:, None])
            m = next_m
        if STATS is None:
            tl.store(OUT + offset, acc / denom[:, None])
        else:
            tl.store(OUT + (part * 64 + h[:, None]) * 512 + d[None, :], acc)
            tl.store(STATS + part * 128 + h, m)
            tl.store(STATS + part * 128 + h + 64, denom)

    @triton.jit
    def _merge(ACC, STATS, OUT, PARTS: tl.constexpr):
        h = tl.program_id(0)
        d = tl.program_id(1) * 128 + tl.arange(0, 128)
        part = tl.arange(0, PARTS)
        m = tl.load(STATS + part * 128 + h)
        weight = tl.exp(m - tl.max(m, 0))
        denom = tl.load(STATS + part * 128 + h + 64)
        acc = tl.load(ACC + (part[:, None] * 64 + h) * 512 + d[None, :])
        result = tl.sum(acc * weight[:, None], 0) / tl.sum(denom * weight, 0)
        tl.store(OUT + h * 512 + d, result)


def _launch(q, local, pool, ids, limits, sink):
    # The evaluator runs one sequence per rank. Decoding needs parallelism over history.
    length = q.size(1)
    k = ids.size(-1) if ids is not None else 0
    parts = 1
    if length == 1 and pool is not None:
        rows = k if ids is not None else pool.size(1)
        parts = min(32, triton.next_power_of_2(triton.cdiv(128 + rows, 64)))
    out = torch.empty_like(q)
    acc = q.new_empty((parts, 64, 512), dtype=torch.float32) if parts > 1 else out
    stats = q.new_empty((parts, 128), dtype=torch.float32) if parts > 1 else None
    _attention[4 * length, 1, parts](
        q, local, pool if pool is not None else local, ids, limits, sink, acc, stats,
        local.size(1) - length, k, HEADS=16, BLOCK=32, num_warps=4, num_stages=1,
    )
    if parts > 1:
        _merge[64, 4](acc, stats, out, PARTS=parts)
    return out


@torch.inference_mode()
def _probe(launch, device):
    # Private generator: backend detection must not change sampling or task RNG state.
    gen = torch.Generator(device=device).manual_seed(17)

    def sample(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=gen)

    q, local, pool = sample(1, 2, 64, 512), sample(1, 2, 512), sample(1, 33, 512)
    sink = torch.linspace(-3, 5, 64, device=device, dtype=torch.float32)
    ids = torch.tensor([[[32, 0, 7], [32, 0, 7]]], device=device, dtype=torch.int32)
    limits = torch.tensor([0, 33], device=device, dtype=torch.int32)

    def reference(query, kv):
        logits = (query.float() @ kv.float().transpose(1, 2)) * 512**-0.5
        p = torch.cat((logits, sink[None, :, None]), -1).softmax(-1)
        return p[..., :-1] @ kv.float()

    first = reference(q[:, 0], local[:, :1])
    for name, bank, selection, visible in (("window", None, None, None), ("CSA", pool, ids, limits),
                                            ("HCA", pool, None, limits)):
        kv = local
        if bank is not None:
            kv = torch.cat((local, bank if selection is None else bank[:, [32, 0, 7]]), 1)
        expected = torch.stack((first, reference(q[:, 1], kv)), 1)
        for start in range(2 if bank is not None else 1):
            out = launch(q[:, start:], local, bank, selection[:, start:] if selection is not None else None,
                         visible[start:] if visible is not None else None, sink)
            ref = expected[:, start:]
            if out.shape != ref.shape or out.dtype != q.dtype or not torch.all(
                (out.float() - ref).norm(dim=-1) <= 0.03 * ref.norm(dim=-1)
            ):
                raise ValueError(f"{name} failed the BF16 attention probe (length={2-start})")


@cache
def _detect(device):
    if triton is None:
        reason = "Triton unavailable"
    else:
        try:
            _probe(_launch, device)
            return _launch
        except (TritonError, CalledProcessError, OSError, ValueError) as exc:
            reason = str(exc)
    warnings.warn(f"SM80 attention unavailable on {device} ({reason}). Using BF16 PyTorch.", RuntimeWarning)
    return None


def get_sparse_attention(device, dtype, g):
    device = torch.device(device)
    if (device.type == "cuda" and dtype == torch.bfloat16 and (g.heads, g.dim, g.window) == (64, 512, 128)
            and torch.cuda.get_device_capability(device) == (8, 0)):
        return _detect(device)
    return None
