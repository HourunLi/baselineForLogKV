"""Compare a single grouped Infini memory read against the streaming PyTorch implementation."""
import os

import pytest
import torch
from torch.nn import functional as F


def _device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+ CUDA or the Triton interpreter")
    return "cuda"


@pytest.mark.parametrize("heads,state", [(4, "empty"), (4, "clamped"), (32, "active")])
@torch.no_grad()
def test_single_token_grouped_read(heads, state):
    device = _device()
    from infini_attention.triton_decode import decode

    groups = heads // 4
    rng = torch.Generator(device=device).manual_seed(11)
    def sample(*shape):
        return torch.randn(*shape, device=device, generator=rng)

    query = F.elu(sample(1, heads, 1, 128).bfloat16().float()) + 1
    local = sample(1, heads, 3, 128).bfloat16()[:, :, 1:2]
    gates = torch.tensor([-30., 0., 2., 30.], device=device).repeat(groups)
    m, z = sample(1, groups, 128, 128), sample(1, groups, 128, 1).abs()
    if state == "empty":
        m.zero_()
        z.zero_()
    elif state == "clamped":
        m.mul_(1e-10)
        z.mul_(1e-12)
    else:
        gates[4:] = sample(heads - 4) * 4 + 2
    before = (m.clone(), z.clone())
    q = query.view(1, groups, 4, 128)
    memory = ((q @ m) / (q @ z).clamp_min(1e-8)).view_as(query)
    ref = torch.lerp(local.float(), memory, (gates - 2).sigmoid()[None, :, None, None]).bfloat16()
    got = decode(query, m, z, local, gates)
    torch.testing.assert_close(got, ref, rtol=torch.finfo(torch.bfloat16).eps, atol=2e-6)
    assert (got.float() - ref.float()).norm() < 1e-3 * ref.float().norm()
    torch.testing.assert_close((m, z), before, atol=0, rtol=0)
    with torch.enable_grad(), pytest.raises(ValueError, match="no_grad"):
        decode(query, m, z, local, gates)
