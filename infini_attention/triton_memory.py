"""Infini pre-RoPE memory readout. Keep both FP32 matrix products in PyTorch."""
import os

import torch
import triton
import triton.language as tl

from .triton_rope import _bf16

_INTERPRET = os.getenv("TRITON_INTERPRET") == "1"


@triton.jit(do_not_specialize=["t", "ls_h", "ls_t", "ds_h", "ds_t"])
def _blend(N, Den, Local, Gate, Out, DY, DDen, DGate, DLocal,
           t, ls_h, ls_t, ds_h, ds_t, ROWS: tl.constexpr, BACKWARD: tl.constexpr, INTERPRET: tl.constexpr):
    block, h = tl.program_id(0), tl.program_id(1)
    rows = block * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    valid = rows < t
    idx = (h * t + rows)[:, None] * 128 + cols[None, :]
    local = tl.load(Local + h * ls_h + rows[:, None] * ls_t + cols[None, :],
                    valid[:, None], 0.).to(tl.float32)
    numerator = tl.load(N + idx, valid[:, None], 0.)
    den = tl.load(Den + h * t + rows, valid, 1.)
    divisor = tl.maximum(den, 1.e-8)
    divisor = tl.broadcast_to(divisor[:, None], ROWS, 128)
    memory = tl.div_rn(numerator, divisor)
    gate = tl.sigmoid(tl.load(Gate + h) - 2.)
    delta = memory - local
    if BACKWARD:
        dy = tl.load(DY + h * ds_h + rows[:, None] * ds_t + cols[None, :],
                     valid[:, None], 0.).to(tl.float32)
        tl.store(DLocal + idx, _bf16(dy * (1. - gate), INTERPRET), valid[:, None])
        dm = dy * gate
        tl.store(Out + idx, tl.div_rn(dm, divisor), valid[:, None])
        dd = tl.sum(-dm * tl.div_rn(memory, divisor), 1)
        tl.store(DDen + h * t + rows, tl.where(den >= 1.e-8, dd, 0.), valid)
        # One disjoint partial per block. The final reduction is deterministic.
        dg = tl.sum(tl.sum(dy * delta, 1), 0)
        tl.store(DGate + h * tl.num_programs(0) + block, dg * gate * (1. - gate))
    else:
        # Use the same two branches as torch.lerp. Write the layout for o_proj.
        result = tl.where(gate < .5, local + gate * delta, memory - (1. - gate) * delta)
        dest = (rows[:, None] * tl.num_programs(1) + h) * 128 + cols[None, :]
        tl.store(Out + dest, _bf16(result, INTERPRET), valid[:, None])


_ROWS = 8


class _Blend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, numerator, denominator, local, gate):
        _, h, t, _ = local.shape
        ctx.save_for_backward(numerator, denominator, local, gate)
        y = local.new_empty(1, t, h, 128)
        _blend[(triton.cdiv(t, _ROWS), h)](
            numerator, denominator, local, gate, y, None, None, None, None,
            t, local.stride(1), local.stride(2), 0, 0, _ROWS, False, _INTERPRET, num_warps=4, enable_fp_fusion=False)
        return y.transpose(1, 2)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        numerator, denominator, local, gate = ctx.saved_tensors
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        _, h, t, _ = dy.shape
        dn, dd = torch.empty_like(numerator), torch.empty_like(denominator)
        dl = torch.empty_like(local, memory_format=torch.contiguous_format)
        dg = gate.new_empty(h, triton.cdiv(t, _ROWS))
        _blend[(triton.cdiv(t, _ROWS), h)](
            numerator, denominator, local, gate, dn, dy, dd, dg, dl, t,
            local.stride(1), local.stride(2), dy.stride(1), dy.stride(2),
            _ROWS, True, _INTERPRET, num_warps=4, enable_fp_fusion=False)
        return dn, dd, dl, dg.sum(-1)


def read(query, m, z, local, gate):
    """Only for one sequence, 128-dimensional BF16 local attention and FP32 memory."""
    _, heads, length, _ = query.shape
    if length == 1 and not torch.is_grad_enabled():
        from .triton_decode import decode
        return decode(query, m, z, local, gate)
    q = query.view(1, m.size(1), -1, 128)
    numerator = (q @ m).view_as(query)
    denominator = (q @ z).view(1, heads, length, 1)
    return _Blend.apply(numerator, denominator, local, gate)
