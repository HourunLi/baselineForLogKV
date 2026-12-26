# Copyright (c) 2024, Tri Dao, Albert Gu. (selective_state_update.py)
# Copyright (c) 2024, Tri Dao. (layernorm_gated.py, based on the Triton LayerNorm tutorial)
# Apache-2.0. Adapted from state-spaces/mamba at e9594ce1c732d97440f0332fdc43170a2294dbfa.
"""Specialize the official inference kernels for the NVIDIA 8B layout.

Read preprocessed scalar dt, keep our FP32 [N,P] state in place, and combine
the optional cross-tile readout, skip and grouped gated RMSNorm with both BF16 roundings.
"""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _step(State, X, B, C, Dt, Decay, Out, xh, xd, bg, bn, cg, cn, dh, BLOCK: tl.constexpr):
    # One program owns these state columns for exactly one head.
    h = tl.program_id(1)
    group = h // 16
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = tl.arange(0, 128)
    ptr = State + (h * 128 + n[:, None]) * 64 + p[None, :]
    state = tl.load(ptr)
    x = tl.load(X + h * xh + p * xd).to(tl.float32)
    b = tl.load(B + group * bg + n * bn).to(tl.float32)
    c = tl.load(C + group * cg + n * cn).to(tl.float32)
    dt = tl.load(Dt + h * dh)
    decay = tl.load(Decay + h)
    db = b * dt
    state = state * decay + db[:, None] * x[None, :]
    tl.store(ptr, state)
    out = tl.sum(state * c[:, None], axis=0)
    tl.store(Out + h * 64 + p, out)


def step(x, b, c, dt, a, state):
    """Advance the original FP32 cache once. D*x is added by norm()."""
    h = x.size(1)
    if (torch.is_grad_enabled() or not h or h % 16 or x.shape != (1, h, 1, 64)
            or b.shape != (1, h // 16, 1, 128) or c.shape != b.shape
            or dt.shape != (1, h, 1) or a.shape != (h,) or state.shape != (1, h, 128, 64)
            or not state.is_contiguous() or not x.dtype == b.dtype == c.dtype == torch.bfloat16
            or not state.dtype == dt.dtype == a.dtype == torch.float32
            or any(t.device != x.device for t in (b, c, dt, a, state))):
        raise ValueError("expected one BF16 NVIDIA token and a contiguous FP32 state under no_grad")
    # Match PyTorch exp on the small per-head vector before touching the persistent state.
    decay = (dt.reshape(-1) * a).exp()
    out = state.new_empty(x.shape)
    _step[(4, h)](state, x, b, c, dt, decay, out, x.stride(1), x.stride(-1),
                  b.stride(1), b.stride(-1), c.stride(1), c.stride(-1), dt.stride(1), 16,
                  num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _bf16(x, INTERPRET: tl.constexpr):
    if INTERPRET:
        # Triton's CPU interpreter truncates. Match the GPU's round-to-nearest-even.
        bits = x.to(tl.uint32, bitcast=True)
        hi = ((bits + 32767 + ((bits >> 16) & 1)) >> 16).to(tl.uint16)
        return hi.to(tl.bfloat16, bitcast=True)
    return x.to(tl.bfloat16)


@triton.jit(do_not_specialize=["padded", "yh", "yt", "yd", "xh", "xt", "xd", "zt", "zd"])
def _norm(Y, X, Z, D, W, Out, History, Prefix, padded, yh, yt, yd, xh, xt, xd, zt, zd, INTERPRET: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    offset = tl.arange(0, 1024)
    cols = group * 1024 + offset
    head = cols // 64
    lane = cols % 64
    x = tl.load(X + head * xh + row * xt + lane * xd).to(tl.float32)
    y = tl.load(Y + head * yh + row * yt + lane * yd)
    if History is not None:
        history = tl.load(History + (group * padded + row) * 1024 + offset)
        prefix = tl.load(Prefix + head * padded + row)
        y += history * prefix
    d = tl.load(D + head).to(tl.float32)
    z = tl.load(Z + row * zt + cols * zd).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    # The scan writes BF16 before the FP32 gate and group normalization.
    x = _bf16(y + x * d, INTERPRET).to(tl.float32)
    x *= z * tl.sigmoid(z)
    var = tl.sum(x * x, axis=0) / 1024
    y = x * tl.rsqrt(var + 1.e-5) * w
    tl.store(Out + row * tl.num_programs(1) * 1024 + cols, _bf16(y, INTERPRET))


def norm(y, x, z, D, weight, history=None, prefix=None):
    """Fuse the optional cross-tile read, skip, gated group RMSNorm and output layout."""
    _, h, t, _ = x.shape
    padded = y.size(2)
    if history is not None or prefix is not None:
        if (history is None or prefix is None or history.shape != (h // 16, padded, 1024)
                or prefix.shape != (h, padded) or padded < t
                or any(a.device != x.device or a.dtype != torch.float32 or not a.is_contiguous()
                       for a in (history, prefix))):
            raise ValueError("expected one FP32 readout and per-head prefix for each padded position")
    elif padded != t:
        raise ValueError("unmatched SSD length")
    if (not h or h % 16 or not t or x.shape != (1, h, t, 64) or y.shape != (1, h, padded, 64)
            or z.shape != (1, t, h * 64) or D.shape != (h,) or weight.shape != (h * 64,)
            or y.dtype != torch.float32 or not x.dtype == z.dtype == D.dtype == weight.dtype == torch.bfloat16
            or not D.is_contiguous() or not weight.is_contiguous()
            or any(tensor.device != x.device for tensor in (y, z, D, weight))):
        raise ValueError("expected NVIDIA SSD output and matching BF16 skip, gates and weights")
    out = z.new_empty(z.shape)
    _norm[(t, h // 16)](y, x, z, D, weight, out, history, prefix, padded if history is not None else 0,
                         *y.stride()[1:], *x.stride()[1:], *z.stride()[1:],
                         os.getenv("TRITON_INTERPRET") == "1", num_warps=4, enable_fp_fusion=False)
    return out
