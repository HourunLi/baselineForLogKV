"""Direct Triton vs. the unfused gather, mask, decay and their autograd gradients."""
import os

import pytest
import torch


@pytest.mark.parametrize("n,heads,levels", [(1, 32, 16), (3, 2, 19), (16, 2, 22)])
def test_local_scores_and_gradients(n, heads, levels):
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        device = "cuda"
    else:
        pytest.skip("requires CUDA SM80+ or Triton interpreter")
    from lla_bench.triton_local import local_scores

    torch.manual_seed(15)
    shape = (n, heads, 1, 128, 128)
    scores = torch.randn(shape, device=device)
    lam = torch.rand(n, 128, heads, levels * 2, device=device).transpose(1, 2).unsqueeze(2)[..., 1::2]
    decay = (-torch.rand(n, 128, heads, device=device) * 2).cumsum(1).transpose(1, 2)
    grad = torch.randn_like(scores)
    if n == 3:
        scores = scores.transpose(-1, -2)
        grad = grad.transpose(-1, -2)
    if n == 16:
        scores = scores[:, :1].expand(shape)
        grad = grad[..., :1].expand(shape)
        decay.zero_()
    inputs = tuple(x.requires_grad_() for x in (scores, lam, decay))
    ids = torch.arange(128, device=device)
    levels_idx = torch.bucketize((ids[:, None] ^ ids), 2 ** torch.arange(8, device=device), right=True)
    delta = decay.unsqueeze(-1) - decay.unsqueeze(-2)
    gate = delta.masked_fill(ids[:, None] < ids, -torch.inf).exp()
    expected = scores * lam.gather(-1, levels_idx.expand(shape)) * gate.unsqueeze(2)
    actual = local_scores(*inputs)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    assert torch.count_nonzero(actual.triu(1)) == 0
    grads = torch.autograd.grad(actual, inputs, grad, retain_graph=True)
    for got, ref in zip(grads, torch.autograd.grad(expected, inputs, grad), strict=True):
        torch.testing.assert_close(got, ref, rtol=2e-5, atol=1e-5)
    assert torch.count_nonzero(grads[1][..., 8:]) == 0
    if n == 3:
        for first, again in zip(grads, torch.autograd.grad(actual, inputs, grad), strict=True):
            assert torch.equal(first, again)
