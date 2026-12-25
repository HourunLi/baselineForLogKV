"""V2 grouped local attention and 32K backward replay vs. the serial scan."""
import pytest
import torch
from torch.utils.checkpoint import checkpoint

from lla_bench.recurrence import weak_attention


@pytest.mark.parametrize("length", [8192, 32768])
def test_v2_grouped_scan_preserves_all_gradients_across_carries(length):
    torch.manual_seed(41)
    # A long time constant keeps the earliest keys visible to the final query.
    q, k = (torch.randn(1, 1, length, 4, dtype=torch.bfloat16) for _ in range(2))
    v = torch.randn(1, length, 2, 4).transpose(1, 2)
    decay = -torch.rand(1, length, 2).transpose(1, 2) / length
    lam = torch.rand(1, length, 2, 16).transpose(1, 2)
    inputs = tuple(x.requires_grad_() for x in (q, k, v, decay, lam))
    grad = torch.zeros_like(v)
    grad[:, :, -1].normal_()
    ref = weak_attention(*inputs)
    expected = torch.autograd.grad(ref, inputs, grad)
    assert expected[1][:, :, 0].abs().sum() > 0

    # The same path used by decoder activation checkpointing during KD and CPT.
    actual = checkpoint(weak_attention, *inputs, split_training=True, use_reentrant=False, preserve_rng_state=False)
    assert torch.equal(actual, ref)
    for x, y in zip(torch.autograd.grad(actual, inputs, grad), expected, strict=True):
        assert torch.equal(x, y)


def test_v2_32k_replay_only_saves_input_views_and_live_states():
    length = 32768
    inputs = (torch.rand(1, 1, length, 2), torch.rand(1, 1, length, 2), torch.rand(1, 2, length, 2),
              -torch.rand(1, 2, length), torch.rand(1, 2, length, 16))
    for x in inputs:
        x.requires_grad_()
    sources = {x.untyped_storage().data_ptr() for x in inputs}
    shapes = []

    def pack(tensor):
        if tensor.untyped_storage().data_ptr() not in sources:
            shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        weak_attention(*inputs, split_training=True)
    # At group i there is one state per set bit of its prefix length.
    assert shapes == [(1, 2, 2, 2)] * sum(i.bit_count() for i in range(16))
