import os

import pytest
import torch


def _device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+ CUDA or Triton interpreter")
    return "cuda"


def _reference(q, x, carry, lam, decay, local, live):
    outputs = []
    for i in range(len(x)):
        y, state = local[i], x[i:i+1]
        for level, prev in live.items():
            y = y + (q[i] @ prev[0, :, None]) * (decay[i].unsqueeze(-1) * lam[i, ..., level+1, None])
            live[level] = prev * carry[i]
        outputs.append(y.squeeze(1))
        j = 7
        while j in live:
            state = live.pop(j) + state
            j += 1
        live[j] = state
    return torch.cat(outputs, dim=1).unsqueeze(0), live


@pytest.mark.parametrize("n,levels", [(1, ()), (7, ()), (3, (7, 8, 9, 12, 16)), (16, (19, 12, 11))])
def test_cross_tile_outputs_and_gradients(n, levels):
    device = _device()
    from lla_bench.triton_scan import scan

    torch.manual_seed(4)
    def sample(*tail):
        return torch.randn(n, 2, *tail, device=device) * .3
    args = [sample(1, 128, 128), sample(128, 128), sample(1, 1).sigmoid(),
            sample(1, 128, 21), sample(1, 128).sigmoid(), sample(1, 128, 128)]
    live = {j: torch.randn(1, 2, 128, 128, device=device) for j in levels}
    sources = [x.requires_grad_() for x in (*args, *live.values())]
    a, ref = _reference(*args, live.copy())
    b, tail = scan(*args, live.copy())
    assert tuple(tail) == tuple(ref)
    actual, expected = (b, *tail.values()), (a, *ref.values())
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
    grads = tuple(torch.randn_like(y) for y in expected)
    ref_grads = torch.autograd.grad(expected, sources, grads, allow_unused=True, materialize_grads=True)
    actual_grads = torch.autograd.grad(actual, sources, grads)
    for i, (g, want) in enumerate(zip(actual_grads, ref_grads, strict=True)):
        torch.testing.assert_close(g, want, atol=2e-4, rtol=5e-5, msg=lambda msg: f"input {i}: {msg}")
