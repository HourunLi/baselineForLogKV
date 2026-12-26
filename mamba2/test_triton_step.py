"""Check NVIDIA Mamba-2 decode and the two BF16 rounding points without real weights."""
import os

import pytest
import torch
from torch.nn import functional as F


def _device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+ or the Triton interpreter")
    return "cuda"


@pytest.mark.parametrize("heads", [16, 128])
@torch.no_grad()
def test_streaming_step(heads):
    device = _device()
    from triton_step import step

    torch.manual_seed(932)
    groups = heads // 16
    count = 3 if heads == 16 else 1
    state = torch.randn(1, heads, 128, 64, device=device)
    ptr = state.data_ptr()
    ref = state.clone()
    dt = torch.rand(1, heads, count, device=device)
    a = -torch.rand(heads, device=device)
    def sample(h, d):
        return torch.randn(1, h, d, count, device=device).bfloat16().transpose(-1, -2)
    x = sample(heads, 64)
    b, c = sample(groups, 128), sample(groups, 128)
    for i in range(count):
        u, k, r, delta = (t[:, :, i:i+1] for t in (x, b, c, dt))
        decay = (delta * a[None, :, None]).exp()[..., None]
        ref = decay * ref + (delta.unsqueeze(-1) * k.float().repeat_interleave(16, 1).transpose(-1, -2)) * u.float()
        expected = r.float().repeat_interleave(16, 1) @ ref
        result = step(u, k, r, delta, a, state)
        assert state.data_ptr() == ptr
        torch.testing.assert_close(state, ref, rtol=0, atol=0)
        torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("heads,length,layout,pad", [
    (16, 1, "token", None), (128, 9, "channel", None), (16, 65, "token", None),
    (128, 7, "channel", 57), (16, 64, "token", 0),
])
@torch.no_grad()
def test_norm(heads, length, layout, pad):
    device = _device()
    from triton_step import norm

    torch.manual_seed(37)
    def sample(*shape):
        return torch.randn(*shape, device=device).bfloat16()
    padded = length + (pad or 0)
    if layout == "channel":
        x = sample(1, heads, 64, length).transpose(-1, -2)
        y = torch.randn(1, padded, heads, 64, device=device).transpose(1, 2)
    else:
        x = sample(1, length, heads, 64).transpose(1, 2)
        y = torch.randn(1, heads, padded, 64, device=device)
    z = sample(1, length, heads * 64 + 512)[:, :, :heads * 64]
    d = sample(heads)
    weight = sample(heads * 64)
    history = prefix = None
    combined = y[:, :, :length]
    if pad is not None:
        history = torch.randn(heads // 16, padded, 1024, device=device)
        prefix = torch.rand(heads, padded, device=device)
        reads = history.view(heads // 16, padded, 16, 64).transpose(1, 2).reshape(1, heads, padded, 64)
        combined = (y + reads * prefix[None, :, :, None])[:, :, :length]
    mixed = (combined + x.float() * d[None, :, None, None]).transpose(1, 2).reshape_as(z)
    def ref(value):
        gated = (value * F.silu(z.float())).reshape(1, length, heads // 16, 1024)
        scaled = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + 1e-5)
        return (scaled.reshape_as(z) * weight).bfloat16()
    expected = ref(mixed.bfloat16().float())
    assert not torch.equal(expected, ref(mixed))
    got = norm(y, x, z, d, weight, history, prefix)
    assert got.is_contiguous() and got.dtype == torch.bfloat16
    assert (got.float() - expected.float()).norm() / expected.float().norm() < 5e-4
