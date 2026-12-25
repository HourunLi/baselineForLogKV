import os

import pytest
import torch


def device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return "cuda"
    pytest.skip("requires CUDA SM80+ or Triton interpreter")


@pytest.mark.parametrize("length", [1, 13, 128])
def test_memory_read_and_gradients(length):
    dev = device()
    from infini_attention.triton_memory import read
    torch.manual_seed(72)
    def sample(*shape):
        return torch.randn(*shape, device=dev)
    query = (sample(1, 8, length, 128).abs() + .5).requires_grad_()
    m = sample(1, 2, 128, 128)
    z = sample(1, 2, 128, 1).abs()
    # The first group sees empty memory. Its denominator gradient must be zero.
    m[:, 0].zero_()
    z[:, 0].zero_()
    local = sample(1, length, 8, 128).bfloat16().transpose(1, 2)
    gate = torch.linspace(-3., 7., 8, device=dev)
    inputs = [x.requires_grad_() for x in (query, m, z, local, gate)]
    q = query.reshape(1, 2, -1, 128)
    ref = ((q @ m) / (q @ z).clamp_min(1.e-8)).view_as(query)
    ref = torch.lerp(local.float(), ref, (gate - 2.).sigmoid()[None, :, None, None]).bfloat16()
    got = read(*inputs)
    assert got.transpose(1, 2).is_contiguous()
    dy = torch.randn_like(got)
    actual = [got, *torch.autograd.grad(got, inputs, dy)]
    expected = [ref, *torch.autograd.grad(ref, inputs, dy)]
    for name, a, b in zip(("Y", "dQ", "dm", "dz", "dl", "dg"), actual, expected, strict=True):
        assert a.dtype == b.dtype
        relative = (a.float()-b.float()).norm() / b.float().norm().clamp_min(1e-8)
        assert relative < (2.e-3 if b.dtype == torch.bfloat16 else 5.e-5), (name, relative)
    assert actual[3][:, 0].count_nonzero() == 0
