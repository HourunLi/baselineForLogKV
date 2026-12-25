"""FP32 local weights for one or more full 128-token weak HAttention tiles."""
import torch
import triton
import triton.language as tl


@triton.jit
def _local(Scores, Lam, Decay, Out, Grad, DLam, DRow, DCol,
           sn, sh, si, sj, ln, lh, li, lj, dn, dh, di, gn, gh, gi, gj, levels,
           BACKWARD: tl.constexpr, ROWS: tl.constexpr):
    block, h, n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = block * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128)
    i, j = row[:, None], col[None, :]
    base = (n * tl.num_programs(1) + h) * 128
    # bit_length(i xor j) is the FP32 exponent + 1 for these exact small integers.
    xor = i ^ j
    level = tl.maximum((xor.to(tl.float32).to(tl.int32, bitcast=True) >> 23) - 126, 0)
    scores = tl.load(Scores + n * sn + h * sh + i * si + j * sj)
    weight = tl.load(Lam + n * ln + h * lh + i * li + level * lj)
    decay = Decay + n * dn + h * dh
    delta = tl.load(decay + i * di) - tl.load(decay + j * di)
    gate = tl.exp(tl.where(i >= j, delta, -float("inf")))
    out = Out + (base + i) * 128 + j
    if BACKWARD:
        grad = tl.load(Grad + n * gn + h * gh + i * gi + j * gj)
        ds = grad * gate
        tl.store(out, ds * weight)
        dw = ds * scores
        for k in tl.static_range(8):
            tl.store(DLam + (base + row) * levels + k, tl.sum(tl.where(level == k, dw, 0.), 1))
        # Each block owns a disjoint partial column sum. No atomics in either reduction.
        dd = tl.where(i >= j, (grad * (scores * weight)) * gate, 0.)
        tl.store(DRow + base + row, tl.sum(dd, 1))
        tl.store(DCol + base * (128 // ROWS) + block * 128 + col, tl.sum(dd, 0))
    else:
        tl.store(out, scores * weight * gate)


_ROWS = 16


class _LocalScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, lam, decay):
        n, heads = scores.shape[:2]
        if (scores.shape != (n, heads, 1, 128, 128) or lam.shape[:-1] != scores.shape[:-1]
                or lam.size(-1) < 8 or decay.shape != (n, heads, 128)
                or any(x.dtype != torch.float32 or x.device != scores.device for x in (scores, lam, decay))):
            raise ValueError("expected full 128-token FP32 V2 tiles on one device")
        ctx.save_for_backward(scores, lam, decay)
        out = torch.empty_like(scores, memory_format=torch.contiguous_format)
        _local[(128 // _ROWS, heads, n)](
            scores, lam, decay, out, None, None, None, None,
            *scores.stride()[:2], *scores.stride()[-2:], *lam.stride()[:2], *lam.stride()[-2:],
            *decay.stride(), 0, 0, 0, 0, lam.size(-1), False, _ROWS, num_warps=4, enable_fp_fusion=False)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        scores, lam, decay = ctx.saved_tensors
        n, heads = scores.shape[:2]
        ds = torch.empty_like(scores, memory_format=torch.contiguous_format)
        dl = torch.zeros_like(lam, memory_format=torch.contiguous_format)
        dr = torch.empty_like(decay, memory_format=torch.contiguous_format)
        dc = decay.new_empty((n, heads, 128 // _ROWS, 128))
        _local[(128 // _ROWS, heads, n)](
            scores, lam, decay, ds, grad, dl, dr, dc,
            *scores.stride()[:2], *scores.stride()[-2:], *lam.stride()[:2], *lam.stride()[-2:],
            *decay.stride(), *grad.stride()[:2], *grad.stride()[-2:], lam.size(-1), True, _ROWS,
            num_warps=8, enable_fp_fusion=False)
        return ds, dl, dr.sub_(dc.sum(-2))


local_scores = _LocalScores.apply
