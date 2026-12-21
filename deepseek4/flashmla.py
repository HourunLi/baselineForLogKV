"""Optional BF16 sparse prefill via deepseek-ai/FlashMLA@ba89a346 (SM90)."""

from functools import cache, partial
import math
import warnings

import torch
from torch.nn import functional as F


def _prefill(kernel, q, kv, indices, sink):
    # SM90 phase1.cuh consumes two 64-entry index tiles per iteration.
    pad = -indices.size(-1) % 128
    if pad:
        indices = F.pad(indices, (0, pad), value=-1)
    out, _, _ = kernel(
        q.squeeze(0).contiguous(),
        kv.transpose(0, 1).contiguous(),
        indices.transpose(0, 1).contiguous(),
        sm_scale=q.size(-1) ** -0.5,
        d_v=512,
        attn_sink=sink.float().contiguous(),
    )
    return out.unsqueeze(0)


def _probe(prefill, device):
    # SM100-only builds also report version 1.0.0. Check the actual sink and padding semantics.
    q = torch.zeros(1, 2, 64, 512, device=device, dtype=torch.bfloat16)
    kv = q.new_ones(1, 2, 512)
    kv[:, 0].zero_()
    indices = torch.full((1, 2, 128), -1, dtype=torch.int32, device=device)
    indices[0, 0, 0], indices[0, 0, 1], indices[0, 1, -1] = 0, 1, 1
    out = prefill(q, kv, indices, q.new_full((64,), math.log(2), dtype=torch.float32))
    expected = q.new_tensor([1 / 4, 1 / 3]).view(1, 2, 1, 1)
    if out.shape != q.shape or out.dtype != q.dtype or not torch.allclose(out, expected, atol=0.004):
        raise ValueError("BF16 sparse prefill failed the attention sink and index probe")


@cache
def _detect(device):
    try:
        if torch.cuda.get_device_capability(device) != (9, 0):
            raise ValueError("requires a Hopper GPU (SM90)")
        from flash_mla import flash_mla_sparse_fwd

        prefill = partial(_prefill, flash_mla_sparse_fwd)
        _probe(prefill, device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and any(
            s in str(exc).lower() for s in ("out of memory", "illegal memory access", "device-side assert")
        ):
            raise
        warnings.warn(f"FlashMLA unavailable on {device} ({exc}). Using BF16 PyTorch prefill.", RuntimeWarning)
        return None
    return prefill


def get_flashmla(device, dtype, g):
    device = torch.device(device)
    if device.type != "cuda" or dtype != torch.bfloat16 or (g.heads, g.dim) != (64, 512):
        return None
    return _detect(device)
