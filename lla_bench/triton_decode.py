"""Single-token weak Mamba-2 attention for the V2 cache."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["prefix", "carry", "levels"])
def _decode(Q, K, V, Decay, L, States, Out, prefix, carry, levels,
            HEADS_PER_GROUP: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr):
    # One program owns these value columns at every level. No other program
    # reads or writes the same matrix elements, including during binary carry.
    bh = tl.program_id(1)
    group = bh // HEADS_PER_GROUP
    rows = tl.arange(0, DK)
    cols = tl.program_id(0) * BV + tl.arange(0, BV)
    q = tl.load(Q + group * DK + rows).to(tl.float32)
    k = tl.load(K + group * DK + rows).to(tl.float32)
    v = tl.load(V + bh * DV + cols).to(tl.float32)
    decay = tl.load(Decay + bh)
    lam = L + bh * levels
    y = (tl.sum(q * k, axis=0) * tl.load(lam).to(tl.float32)) * v
    state = k[:, None] * v[None, :]
    matrix = States + (bh * DK + rows[:, None]) * DV + cols[None, :]
    stride = tl.num_programs(1) * DK * DV
    level = 0
    bits = prefix
    while bits > 0:
        if (bits & 1) != 0:
            prev = tl.load(matrix + level * stride)
            read = tl.sum(q[:, None] * prev, axis=0)
            y += read * (decay * tl.load(lam + level + 1).to(tl.float32))
            prev *= decay
            tl.store(matrix + level * stride, prev)
            if level < carry:
                state = prev + state
        bits = bits >> 1
        level += 1
    tl.store(matrix + carry * stride, state)
    tl.store(Out + bh * DV + cols, y)


def decode(q, k, v, log_decay, weights, cache):
    """Append one token to the same FP32 level-major cache used by the tiled prefill."""
    batch, heads, length, dv = v.shape
    groups, dk = q.size(1), q.size(-1)
    count = cache.count
    levels = weights.size(-1)
    if (length != 1 or count < 0 or count >= cache.window or levels < count.bit_length() + 1
            or heads % groups or dk != 128 or dv != 128 or q.shape != (batch, groups, 1, dk)
            or k.shape != q.shape or log_decay.shape != v.shape[:3] or weights.shape[:-1] != v.shape[:3]
            or cache.states.shape != (cache.window.bit_length(), batch, heads, dk, dv)
            or cache.states.dtype != torch.float32 or not cache.states.is_contiguous()
            or torch.is_grad_enabled()):
        raise ValueError("expected one V2 decode token and a compatible contiguous FP32 cache under no_grad")
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    # Keep PyTorch's exp for the decay shared by all columns. A per-element
    # approximation here would change the persistent state at every token.
    decay = log_decay.float().exp().contiguous()
    carry = (count ^ (count + 1)).bit_length() - 1
    _decode[(dv // 16, batch * heads)](
        q.contiguous(), k.contiguous(), v.contiguous(), decay, weights.contiguous(), cache.states, out,
        count, carry, levels, heads // groups, dk, dv, 16, num_warps=4, enable_fp_fusion=False)
    cache.count = count + 1
    return out
