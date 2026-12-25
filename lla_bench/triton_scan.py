"""FP32 cross-tile scan for V2. Pack only live binary levels, in batches of <=16 tiles."""
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n"])
def _carry(X, C, Offsets, P, DP, DX, DC, n, H: tl.constexpr, W: tl.constexpr,
           BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    # Each lane owns one matrix element across all times and levels.
    bid = tl.program_id(0)
    h = bid // (W // BLOCK)
    cols = bid * BLOCK + tl.arange(0, BLOCK)
    for step in tl.range(0, n, num_stages=1):
        i = n - step - 1 if BACKWARD else step
        first = tl.load(Offsets + i)
        end = tl.load(Offsets + i + 1)
        last = tl.load(Offsets + i + 2) - 1
        keep = last - end
        alpha = tl.load(C + i * H + h)
        leaf = i * H * W + cols
        dst = last * H * W + cols
        if BACKWARD:
            change = tl.load(DP + dst)
            tl.store(DX + leaf, change)
            dc = tl.full((BLOCK,), 0., tl.float32)
        else:
            change = tl.load(X + leaf)
        # Packed rows are high-to-low. Decay all slots, merging the low
        # suffix in increasing level order, like the serial binary carry.
        for j in tl.range(0, end - first, num_stages=1):
            slot = end - 1 - j
            src = slot * H * W + cols
            out = (end + slot - first) * H * W + cols
            old = tl.load(P + src)
            if BACKWARD:
                g = change
                if slot - first < keep:
                    g = tl.load(DP + out)
                dc += old * g
                tl.store(DP + src, tl.load(DP + src) + g * alpha)
            else:
                if slot - first < keep:
                    tl.store(P + out, old * alpha)
                else:
                    change = old * alpha + change
        if BACKWARD:
            tl.store(DC + i * (H * W // BLOCK) + bid, tl.sum(dc, 0))
        else:
            tl.store(P + dst, change)


@triton.jit(do_not_specialize=["levels"])
def _read(R, Lam, Decay, Local, Offsets, Order, ScaleIdx, Y, DL, DD, levels,
          H: tl.constexpr, T: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, MODE: tl.constexpr):
    # MODE 0: add reads. MODE 1: differentiate the scales and reads.
    # MODE 2: sum the per-level query gradients without atomics.
    th = tl.program_id(1)
    tile = th // H
    h = th % H
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    idx = (th * T + row)[:, None] * D + tl.arange(0, D)[None, :]
    first = tl.load(Offsets + tile)
    end = tl.load(Offsets + tile + 1)
    if MODE == 2:
        acc = tl.full((ROWS, D), 0., tl.float32)
    else:
        acc = tl.load(Local + idx)
        decay = tl.load(Decay + th * T + row)
        dd = tl.full((ROWS,), 0., tl.float32)
    for j in tl.range(0, end - first, num_stages=1):
        p = first + j if MODE == 0 else end - 1 - j
        edge = tl.load(Order + p)
        rid = ((edge * H + h) * T + row)[:, None] * D + tl.arange(0, D)[None, :]
        read = tl.load(R + rid)
        if MODE == 2:
            acc += read
        else:
            lid = (th * T + row) * levels + tl.load(ScaleIdx + p)
            scale = tl.load(Lam + lid)
            if MODE == 0:
                acc += read * (decay * scale)[:, None]
            else:
                ds = tl.sum(acc * read, 1)
                tl.store(Y + rid, acc * (decay * scale)[:, None])
                tl.store(DL + lid, ds * decay)
                dd += ds * scale
    if MODE == 1:
        tl.store(DD + th * T + row, dd)
    else:
        tl.store(Y + idx, acc)


@lru_cache(maxsize=1024)
def _plan(levels, n, device):
    # Packed slots follow numeric order for carry; sum reads in the original
    # dict order, which may differ after resuming from a persistent cache.
    live = dict.fromkeys(levels)
    offsets, order, scales, tiles = [0], [], [], []
    for i in range(n):
        slots = {k: j for j, k in enumerate(sorted(live, reverse=True), offsets[-1])}
        order.extend(slots[k] for k in live)
        scales.extend(k + 1 for k in live)
        tiles.extend([i] * len(live))
        offsets.append(len(order))
        level = 7  # 128-token leaves
        while level in live:
            del live[level]
            level += 1
        live[level] = None
    offsets.append(len(order) + len(live))
    # One small transfer per distinct layout. Indices have no gradients.
    data = torch.tensor(offsets + order + scales + tiles, dtype=torch.int32, device=device)
    return tuple(live), offsets[-1], data.split([len(offsets)] + [len(order)] * 3)


def _mm(x, y, out=None):
    # Keep the same FP32 cuBLAS products as the original HAttention path.
    return torch.bmm(x.flatten(0, 1), y.flatten(0, 1),
                     out=None if out is None else out.flatten(0, 1)).view(*x.shape[:3], y.size(-1))


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, state, carry, lam, decay, local, initial, count, plan):
        offsets, order, scales, tiles = plan
        n, h, t, d = query.shape
        packed = state.new_empty(count, h, d, d)
        packed[:len(initial)].copy_(initial)
        _carry[(h*d*d//256,)](state, carry, offsets, packed, None, None, None, n, h, d*d, 256, False,
                              num_warps=4, enable_fp_fusion=False)
        edges = len(tiles)
        reads = _mm(query.index_select(0, tiles), packed[:edges])
        out = torch.empty_like(local)
        _read[(t//8, n*h)](reads, lam, decay, local, offsets, order, scales, out, None, None,
                            lam.size(-1), h, t, d, 8, 0, num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(query, carry, lam, decay, packed, reads)
        ctx.plan, ctx.initial = plan, len(initial)
        # A view would pin every intermediate level across the next group.
        return out, packed[edges:].clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dfinal):
        query, carry, lam, decay, packed, reads = ctx.saved_tensors
        offsets, order, scales, tiles = ctx.plan
        n, h, t, d = query.shape
        dy = dy.contiguous()
        dl, dd, dr = torch.zeros_like(lam), torch.empty_like(decay), torch.empty_like(reads)
        _read[(t//8, n*h)](reads, lam, decay, dy, offsets, order, scales, dr, dl, dd,
                            lam.size(-1), h, t, d, 8, 1, num_warps=4, enable_fp_fusion=False)
        edges = len(tiles)
        dq = torch.empty_like(query)
        parts = _mm(dr, packed[:edges].transpose(-2, -1))
        _read[(t//8, n*h)](parts, None, None, None, offsets, order, None, dq, None, None,
                            lam.size(-1), h, t, d, 8, 2, num_warps=4, enable_fp_fusion=False)
        del parts
        dp = torch.empty_like(packed)
        _mm(query.index_select(0, tiles).transpose(-2, -1), dr, dp[:edges])
        dp[edges:].copy_(dfinal)
        dx = torch.empty_like(query)
        dc = query.new_empty(n, h, d*d//256)
        _carry[(h*d*d//256,)](None, carry, offsets, packed, dp, dx, dc, n, h, d*d, 256, True,
                              num_warps=4, enable_fp_fusion=False)
        return dq, dx, dc.sum(-1), dl, dd, dy, dp[:ctx.initial].clone(), None, None


def scan(query, states, carry, lam, read_decay, local, live):
    """One sequence, T=K=V=128 per tile, arbitrary preceding whole-tile prefix."""
    n, h, _, t, d = query.shape
    if t != d or d != 128 or min(live, default=7) < 7:
        raise ValueError("cross-tile scan requires aligned 128-token blocks")
    final, count, plan = _plan(tuple(live), n, query.device)
    initial = (torch.cat([live[k] for k in sorted(live, reverse=True)]) if live
               else states.new_empty(0, h, d, d))
    out, tail = _Scan.apply(query.squeeze(2).contiguous(), states.contiguous(), carry.reshape(n, h).contiguous(),
                            lam.squeeze(2).contiguous(), read_decay.squeeze(2).contiguous(),
                            local.squeeze(2).contiguous(), initial, count, plan)
    by_level = dict(zip(sorted(final, reverse=True), tail.split(1), strict=True))
    return out.transpose(0, 1).reshape(1, h, n*t, d), {k: by_level[k] for k in final}
