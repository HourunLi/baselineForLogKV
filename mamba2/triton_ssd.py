"""FP32 NVIDIA SSD prefill, with the original 8 x 64 two-level scan boundaries."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["length", "tiles", "sxh", "sxt", "sxd"])
def _pack(X, DT, Prefix, CB, Decay, Scaled, Weighted, length, tiles, sxh, sxt, sxd, ROWS: tl.constexpr):
    # A row of the triangular SSD matrix and a row of x both have 64 columns.
    ht = tl.program_id(1)
    h, tile = ht // tiles, ht % tiles
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 64)
    time = tile * 64 + row
    pref = tl.load(Prefix + ht * 64 + row)
    diff = pref[:, None] - tl.load(Prefix + ht * 64 + col)[None, :]
    idx = row[:, None] * 64 + col[None, :]
    group_tile = (h // 16) * tiles + tile
    cb = tl.load(CB + group_tile * 4096 + idx)
    decay = tl.where(row[:, None] >= col[None, :], tl.exp(tl.minimum(diff, 0.)), 0.)
    tl.store(Decay + ht * 4096 + idx, cb * decay)
    x = tl.load(X + h * sxh + time[:, None] * sxt + col[None, :] * sxd,
                time[:, None] < length, 0.).to(tl.float32)
    scaled = x * tl.load(DT + ht * 64 + row)[:, None]
    tl.store(Scaled + ht * 4096 + idx, scaled)
    tail = tl.exp(tl.load(Prefix + ht * 64 + 63) - pref)
    # Pack the 16 heads as adjacent output columns. K and C stay shared.
    dest = (group_tile * 64 + row[:, None]) * 1024 + (h % 16) * 64 + col[None, :]
    tl.store(Weighted + dest, scaled * tail[:, None])


@triton.jit(do_not_specialize=["tiles"])
def _carry(Delta, Cross, Factor, Last, State, Before, tiles, BLOCK: tl.constexpr):
    # Each lane owns one FP32 state coordinate for every window in this call.
    h = tl.program_id(1)
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    grouped = (pos // 64) * 1024 + (h % 16) * 64 + pos % 64
    state_ptr = State + h * 8192 + pos
    state = tl.load(state_ptr)
    windows = (tiles + 7) // 8
    for w in tl.range(0, windows, num_stages=1):
        base = (h * windows + w) * 8
        updates = ()
        for i in tl.static_range(8):
            tile = w * 8 + i
            offset = ((h // 16) * tiles + tile) * 131072 + grouped
            delta = tl.load(Delta + offset, tile < tiles, 0.)
            mix = tl.full((BLOCK,), 0., tl.float32)
            for j in tl.static_range(i):
                mix += tl.load(Cross + (base + i) * 8 + j) * updates[j]
            prev = mix + tl.load(Factor + base + i) * state
            tl.store(Before + offset, prev, tile < tiles)
            if (tile == tiles - 1) | (i == 7):
                if tile < tiles:
                    state = prev * tl.load(Last + base + i) + delta
            updates += (delta,)
    tl.store(state_ptr, state)


def prefill(x, b, c, dt, a, state):
    """Advance one FP32 state in place. Return local and grouped history terms for norm()."""
    _, h, length, d = x.shape
    g = h // 16
    if (torch.is_grad_enabled() or x.shape != (1, g * 16, length, 64) or not g or not 64 <= length <= 2048
            or b.shape != (1, g, length, 128) or c.shape != b.shape or dt.shape != (1, h, length)
            or a.shape != (h,) or state.shape != (1, h, 128, 64) or not state.is_contiguous()
            or not x.dtype == b.dtype == c.dtype == torch.bfloat16
            or not state.dtype == dt.dtype == a.dtype == torch.float32
            or any(t.device != x.device for t in (b, c, dt, a, state))):
        raise ValueError("expected a single NVIDIA SSD prefill chunk with contiguous FP32 state")
    pad = -length % 64
    tiles = (length + pad) // 64
    def grouped(t):
        t = t.float()
        if pad:
            t = F.pad(t, (0, 0, 0, pad))
        return t.reshape(g * tiles, 64, 128)

    keys, reads = grouped(b), grouped(c)
    cb = torch.bmm(reads, keys.transpose(1, 2))
    step = (F.pad(dt, (0, pad)) if pad else dt).contiguous().view(h, tiles, 64)
    prefix = (step * a[:, None, None]).cumsum(-1)
    decay = state.new_empty(h * tiles, 64, 64)
    scaled = torch.empty_like(decay)
    weighted = state.new_empty(g * tiles, 64, 1024)
    _pack[(4, h * tiles)](x, step, prefix, cb, decay, scaled, weighted, length, tiles,
                          *x.stride()[1:], 16, num_warps=4, enable_fp_fusion=False)
    within = torch.bmm(decay, scaled)
    del decay, scaled, step, cb
    delta = torch.bmm(keys.transpose(1, 2), weighted)
    del weighted, keys

    # Cumulative sums reset every eight tiles, including the final partial window.
    end = F.pad(prefix[..., -1], (0, -tiles % 8)).view(h, -1, 8)
    ends = end.cumsum(-1)
    begins = F.pad(ends[..., :-1], (1, 0))
    cross = (begins.unsqueeze(-1) - ends.unsqueeze(-2)).clamp_max_(0).exp_()
    before = torch.empty_like(delta)
    _carry[(64, h)](delta, cross, begins.exp(), end.exp(), state, before, tiles, 128,
                    num_warps=4, enable_fp_fusion=False)
    del delta
    history = torch.bmm(reads, before)
    return within.view(1, h, -1, d), history.view(g, -1, 1024), prefix.exp().view(h, -1)


def mix(x, b, c, dt, a, state, z, d, weight):
    """Cached evaluation only. Update the existing state exactly once."""
    from triton_step import norm, step

    if x.size(2) == 1:
        return norm(step(x, b, c, dt, a, state), x, z, d, weight)
    y, history, prefix = prefill(x, b, c, dt, a, state)
    return norm(y, x, z, d, weight, history, prefix)
