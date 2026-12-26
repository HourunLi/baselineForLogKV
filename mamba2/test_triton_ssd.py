import os

import pytest
import torch

from mamba_model import ssd_scan


def _device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA SM80+ or the Triton interpreter")
    return "cuda"


@pytest.mark.parametrize("length,groups,channel_major", [
    (64, 1, False), (71, 2, True), (512, 1, True), (513, 1, False), (2048, 1, True),
])
@torch.no_grad()
def test_two_level_scan_and_state(length, groups, channel_major):
    device = _device()
    from triton_ssd import prefill

    torch.manual_seed(672)
    h = groups * 16
    def sample(heads, dim):
        shape = (1, heads, dim, length) if channel_major else (1, length, heads, dim)
        x = torch.randn(shape, device=device).bfloat16()
        return x.transpose(-2, -1) if channel_major else x.transpose(1, 2)
    x, b, c = sample(h, 64), sample(groups, 128), sample(groups, 128)
    state = torch.randn(1, h, 128, 64, device=device)
    dt = .05 * torch.rand(1, length, h, device=device).transpose(1, 2)
    a = -torch.linspace(.001, 45, h, device=device)
    ref, final = ssd_scan(x.float(), b, c, dt, a, state)
    ptr = state.data_ptr()
    local, hist, factors = prefill(x, b, c, dt, a, state)
    assert ptr == state.data_ptr()
    history = hist.unflatten(-1, (16, 64)).transpose(1, 2).reshape_as(local)
    result = (local + history * factors[None, :, :, None])[:, :, :length]
    torch.testing.assert_close(result, ref, atol=2e-5, rtol=5e-5)
    torch.testing.assert_close(state, final, atol=2e-6, rtol=5e-5)
