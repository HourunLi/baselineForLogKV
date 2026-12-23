"""Optional fused BF16 CSA index scores for SM80 and SM90 inference."""

from functools import cache
from subprocess import CalledProcessError
import warnings

import torch

try:
    import triton
    import triton.language as tl
    from triton.errors import TritonError
except (ImportError, OSError) as exc:
    triton = None
    _import_error = str(exc)


if triton is not None:

    @triton.jit
    def _scores(IQ, KEYS, W, OUT, N, SQB, SQQ, SQH, SQD, SKB, SKK, SKD, SWB, SWQ, SWH, SOB,
                TILE: tl.constexpr):
        # One query and one tile of keys. Per-head logits never leave the program.
        k = tl.program_id(0) * TILE + tl.arange(0, TILE)
        q = tl.program_id(1)
        b = tl.program_id(2)
        h = tl.arange(0, 64)
        d = tl.arange(0, 128)
        iq = tl.load(IQ + b * SQB + q * SQQ + h[:, None] * SQH + d[None, :] * SQD)
        keys = tl.load(KEYS + b * SKB + k[:, None] * SKK + d[None, :] * SKD, k[:, None] < N, 0.0)
        weight = tl.load(W + b * SWB + q * SWQ + h * SWH).to(tl.float32)
        # Match both BF16 einsum outputs. ReLU precedes multiplication by signed weights.
        raw = tl.dot(iq, tl.trans(keys)).to(tl.bfloat16).to(tl.float32)
        score = tl.sum(tl.where(raw < 0, 0.0, raw) * weight[:, None], axis=0)
        tl.store(OUT + b * SOB + q * N + k, score.to(tl.bfloat16).to(tl.float32), k < N)


@cache
def _backend(device, dtype, heads, dim):
    if device.type != "cuda" or dtype != torch.bfloat16 or (heads, dim) != (64, 128):
        return "torch"
    if triton is None:
        reason = _import_error
    elif torch.cuda.get_device_capability(device) not in ((8, 0), (9, 0)):
        reason = "requires SM80 or SM90"
    else:
        # Exercise JIT and BF16 rounding before accepting a backend for the run.
        q = torch.zeros(1, 2, heads, dim, device=device, dtype=dtype)
        q[0, 0, :3, :2] = q.new_tensor([[256, 3], [256, 0], [-1, 0]])
        w = q.new_ones(1, 2, heads)
        w[0, 0, 1] = -1
        try:
            scores = _launch(q, q.new_ones(1, 64, dim), w)
        except (TritonError, CalledProcessError, OSError) as exc:
            reason = str(exc)
        else:
            expected = scores.new_tensor([4, 0]).view(1, 2, 1)
            if torch.equal(scores, expected.expand_as(scores)):
                return f"triton-{triton.__version__}"
            reason = "failed the BF16 index score probe"
    warnings.warn(f"Fused CSA index unavailable on {device} ({reason}). Using BF16 PyTorch.", RuntimeWarning)
    return "torch"


def index_score_backend(device, dtype, g):
    return _backend(torch.device(device), dtype, g.index_heads, g.index_dim)


def fused_index_score(iq, keys, weights):
    """Return FP32 [batch, query, key] scores, or None for the tiled PyTorch path."""
    if _backend(iq.device, iq.dtype, *iq.shape[-2:]) == "torch":
        return None
    return _launch(iq, keys, weights)


def _launch(iq, keys, weights):
    batch, queries = iq.shape[:2]
    n = keys.size(1)
    out = iq.new_empty((batch, queries, n), dtype=torch.float32)
    tile = 64
    _scores[triton.cdiv(n, tile), queries, batch](
        iq, keys, weights, out, n, *iq.stride(), *keys.stride(), *weights.stride(), out.stride(0), TILE=tile
    )
    return out
