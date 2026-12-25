"""Run on CUDA or with TRITON_INTERPRET=1 on a host with Triton."""
import os

import pytest
import torch

from lla_bench.recurrence import MatrixCache, weak_attention


def _device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA SM80+ or Triton interpreter")
    return "cuda"


@pytest.mark.parametrize("start", [0, 127, 128, 2047, 32767, 2**20 - 1])
@torch.no_grad()
def test_single_token_live_reads_decay_and_carries(start):
    device = _device()
    from lla_bench.triton_decode import decode

    torch.manual_seed(start)
    heads, groups, size = (32, 8, 128) if start == 2**20 - 1 else (4, 1, 128)
    reference, fused = [MatrixCache(1, heads, size, size, 2**20 + 1024, device) for _ in range(2)]
    reference.count = fused.count = start
    # Poison inactive levels. Reading one before insertion propagates NaNs.
    reference.states.fill_(float("nan"))
    for level in range(start.bit_length()):
        if start & 1 << level:
            reference.states[level].normal_(std=.1)
    fused.states.copy_(reference.states)
    pointer = fused.states.data_ptr()
    q, k = ((torch.randn(1, groups, 3, size, device=device) * .25).bfloat16() for _ in range(2))
    v = torch.randn(1, heads, 3, size, device=device)
    decay = -torch.rand(1, heads, 3, device=device)
    weights = torch.rand(1, heads, 3, 22, device=device)
    for i in range(3):
        levels = max(16, fused.count.bit_length() + 1)
        args = [x[:, :, i:i+1] for x in (q, k, v, decay, weights[..., :levels])]
        expected = weak_attention(*args, reference)
        actual = decode(*args, fused)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        assert fused.count == reference.count == start + i + 1
        assert fused.states.data_ptr() == pointer
        torch.testing.assert_close(fused.states, reference.states, rtol=0, atol=0, equal_nan=True)
