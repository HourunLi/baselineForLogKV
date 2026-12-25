"""Single-token read from the previous Infini segment, with FP32 normalization and head gates."""
import os

import torch
import triton
import triton.language as tl

from .triton_rope import _bf16


@triton.jit
def _decode(Q, M, Z, Local, Gate, Out, head_stride, D: tl.constexpr, BV: tl.constexpr, INTERPRET: tl.constexpr):
    head = tl.program_id(1)
    group = head // 4
    row = tl.arange(0, D)
    col = tl.program_id(0) * BV + tl.arange(0, BV)
    q = tl.load(Q + head * D + row)
    z = tl.load(Z + group * D + row)
    m = tl.load(M + (group * D + row[:, None]) * D + col[None, :])
    norm = tl.sum(q * z, 0)
    divisor = tl.where(norm < 1e-8, 1e-8, norm)
    memory = tl.div_rn(tl.sum(q[:, None] * m, 0), tl.broadcast_to(divisor, BV))
    local = tl.load(Local + head * head_stride + col).to(tl.float32)
    gate = tl.sigmoid(tl.load(Gate + head) - 2.)
    # As in torch.lerp, interpolate from the closer endpoint.
    delta = memory - local
    mixed = tl.where(gate < .5, local + gate * delta, memory - (1. - gate) * delta)
    tl.store(Out + head * D + col, _bf16(mixed, INTERPRET))


def decode(query, m, z, local, memory_gate):
    """Query already contains ELU + 1. Cache updates stay at the caller's segment boundary."""
    heads = memory_gate.numel()
    if (torch.is_grad_enabled() or heads < 4 or heads % 4 or memory_gate.shape != (heads,)
            or query.shape != (1, heads, 1, 128) or local.shape != query.shape
            or m.shape != (1, heads // 4, 128, 128) or z.shape != (1, heads // 4, 128, 1)
            or local.device != query.device or local.dtype != torch.bfloat16 or local.stride(-1) != 1
            or any(t.device != query.device or t.dtype != torch.float32 or not t.is_contiguous()
                   for t in (query, m, z, memory_gate))):
        raise ValueError("expected one Infini decode token, four heads per KV group and FP32 state under no_grad")
    out = torch.empty_like(query, dtype=torch.bfloat16)
    _decode[(128 // 16, heads)](query, m, z, local, memory_gate, out, local.stride(1), 128, 16,
                               os.getenv("TRITON_INTERPRET") == "1", num_warps=4, enable_fp_fusion=False)
    return out
