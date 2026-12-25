"""Infini Q/K projection checks on SM80+ or the Triton CPU interpreter."""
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


@pytest.mark.parametrize("length,heads,bf16,positive,cache", [
    (1, 32, True, True, False), (13, 8, True, False, True), (8, 8, True, True, True),
    (11, 8, False, True, False), (17, 4, False, False, False),
])
def test_project(length, heads, bf16, positive, cache):
    device = _device()
    from infini_attention.triton_rope import project

    torch.manual_seed(343)
    if cache:
        x = torch.randn(1, heads, length + 7, 128, device=device).bfloat16()[:, :, :length]
    else:
        x = torch.randn(1, length, heads, 128, device=device).transpose(1, 2)
    # Exercise independent coefficients for the two halves and a prefix offset.
    phase = torch.randn(1, length + 9, 128, device=device)
    cos, sin = phase.cos().bfloat16()[:, 9:], phase.sin().bfloat16()[:, 9:]
    x = x.bfloat16() if bf16 else x.requires_grad_()
    a, b = x.chunk(2, -1)
    wanted = x * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]
    rotated, feature = project(x, cos, sin, positive)
    assert rotated.is_contiguous()
    torch.testing.assert_close(rotated, wanted, atol=0., rtol=0.)
    outputs, refs = [rotated], [wanted]
    if positive:
        ref = torch.nn.functional.elu(x.float()) + 1
        assert feature.is_contiguous()
        torch.testing.assert_close(feature, ref, atol=2e-7, rtol=1e-6)
        outputs.append(feature)
        refs.append(ref)
    else:
        assert feature is None
    if x.requires_grad:
        grads = [torch.randn_like(y) for y in refs]
        actual = torch.autograd.grad(outputs, x, grads)[0]
        expected = torch.autograd.grad(refs, x, grads)[0]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
