"""Fused pre-RoPE Infini feature map and segment rotation for 128-wide heads."""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16(x, INTERPRET: tl.constexpr):
    if INTERPRET:
        # Triton's CPU interpreter truncates FP32 -> BF16. Match SM80 round-to-nearest-even.
        u = x.to(tl.uint32, bitcast=True)
        bits = ((u + 32767 + ((u >> 16) & 1)) >> 16).to(tl.uint16)
        return bits.to(tl.bfloat16, bitcast=True)
    return x.to(tl.bfloat16)


@triton.jit(do_not_specialize=["T", "sxh", "sxt"])
def _project(X, C, S, Y, F, DY, DF, T, sxh, sxt, BACKWARD: tl.constexpr,
             POSITIVE: tl.constexpr, BF16: tl.constexpr, INTERPRET: tl.constexpr, ROWS: tl.constexpr):
    h = tl.program_id(1)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 64)
    valid = row[:, None] < T
    trig = row[:, None] * 128 + col[None, :]
    dst = h * T * 128 + trig
    c0 = tl.load(C + trig, valid, 0.).to(tl.float32)
    c1 = tl.load(C + trig + 64, valid, 0.).to(tl.float32)
    s0 = tl.load(S + trig, valid, 0.).to(tl.float32)
    s1 = tl.load(S + trig + 64, valid, 0.).to(tl.float32)
    src = h * sxh + row[:, None] * sxt + col[None, :]
    a = tl.load(X + src, valid, 0.).to(tl.float32)
    b = tl.load(X + src + 64, valid, 0.).to(tl.float32)
    if BACKWARD:
        da = tl.load(DY + dst, valid, 0.).to(tl.float32)
        db = tl.load(DY + dst + 64, valid, 0.).to(tl.float32)
        left, right = da * c0, db * c1
        cross0, cross1 = db * s1, -da * s0
    else:
        left, right = a * c0, b * c1
        cross0, cross1 = -b * s0, a * s1

    if BF16:
        # Preserve the two separately rounded products in the eager path.
        left = _bf16(left, INTERPRET).to(tl.float32)
        right = _bf16(right, INTERPRET).to(tl.float32)
        cross0 = _bf16(cross0, INTERPRET).to(tl.float32)
        cross1 = _bf16(cross1, INTERPRET).to(tl.float32)
    y0, y1 = left + cross0, right + cross1
    if POSITIVE:
        g0 = tl.exp(tl.minimum(a, 0.))
        g1 = tl.exp(tl.minimum(b, 0.))
        if BACKWARD:
            y0 += tl.load(DF + dst, valid, 0.) * g0
            y1 += tl.load(DF + dst + 64, valid, 0.) * g1
        else:
            tl.store(F + dst, tl.where(a > 0., a, g0 - 1.) + 1., valid)
            tl.store(F + dst + 64, tl.where(b > 0., b, g1 - 1.) + 1., valid)
    if BF16:
        y0, y1 = _bf16(y0, INTERPRET), _bf16(y1, INTERPRET)
    tl.store(Y + dst, y0, valid)
    tl.store(Y + dst + 64, y1, valid)


def _launch(x, cos, sin, result, feature=None, dy=None, df=None):
    _, heads, length, _ = x.shape
    rows = 1 if length == 1 else 8
    _project[(triton.cdiv(length, rows), heads)](
        x, cos, sin, result, feature, dy, df, length, x.stride(1), x.stride(2),
        dy is not None, feature is not None or df is not None, x.dtype == torch.bfloat16,
        os.getenv("TRITON_INTERPRET") == "1", rows, num_warps=4, enable_fp_fusion=False)


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, positive):
        ctx.save_for_backward(x, cos, sin)
        result = torch.empty_like(x, memory_format=torch.contiguous_format)
        feature = torch.empty_like(result, dtype=torch.float32) if positive else None
        _launch(x, cos, sin, result, feature)
        return result, feature

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, df):
        x, cos, sin = ctx.saved_tensors
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        _launch(x, cos, sin, dx, dy=dy.contiguous(), df=None if df is None else df.contiguous())
        return dx, None, None, None


def project(x, cos, sin, positive=True):
    """Rotate for local SDPA and optionally map the unrotated heads for memory."""
    if (x.ndim != 4 or x.size(0) != 1 or x.size(-1) != 128 or not x.size(2)
            or x.dtype not in (torch.float32, torch.bfloat16)
            or any(t.shape != (1, x.size(2), 128) or t.device != x.device or t.requires_grad
                   or t.dtype != torch.bfloat16 for t in (cos, sin))):
        raise ValueError("expected 128-wide Infini heads and aligned fixed BF16 rotary embeddings")
    if x.stride(-1) != 1:
        x = x.contiguous()
    return _Rotate.apply(x, cos.contiguous(), sin.contiguous(), positive)
