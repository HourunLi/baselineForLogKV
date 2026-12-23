import pytest
import torch

from kvbench.centroid import compress


def test_many_to_one_merge_and_odd_tail():
    # The first two left keys both choose the first right key. A seventh middle token
    # is protected this round because it has no partner.
    k = torch.ones(1, 1, 87, 2)
    k[0, 0, 16:22] = torch.tensor([[1, 0], [1, 0], [4, 0], [0, 1], [-1, -1], [-1, 0]])
    v = torch.arange(87.).view(1, 1, 87, 1).expand_as(k)
    keys, values = compress(k, v, 85)
    for before, after in ((k, keys), (v, values)):
        assert torch.equal(after[..., :16, :], before[..., :16, :])
        assert torch.equal(after[..., -65:, :], before[..., -65:, :])
        assert torch.equal(after[..., 16, :], before[..., 20, :])
        assert torch.equal(after[..., 17, :], before[..., 16:19, :].mean(-2))
        assert torch.equal(after[..., 18:20, :], before[..., [19, 21], :])


def test_multiple_rounds_preserve_mass_and_use_weighted_centroids():
    # An identity V encodes the original token membership of every centroid.
    k = torch.randn(1, 2, 139, 139, generator=torch.Generator().manual_seed(89))
    v = torch.eye(139).expand_as(k)
    keys, values = compress(k, v, 95)
    members = values.ne(0)
    assert members.sum(-1).max() > 2
    assert torch.all(members.sum(-2) == 1)
    expected = members.float() / members.sum(-1, keepdim=True)
    torch.testing.assert_close(values, expected)
    torch.testing.assert_close(keys, expected @ k)


def test_block_local_matches_and_head_global_ranking():
    # Only the final two-token block has a positive match. A better match for
    # its left key exists in block one, which must be excluded from its search.
    k = torch.zeros(1, 1, 338, 2)
    k[..., ::2, 0] = -1
    k[..., 1::2, 1] = 1
    k[0, 0, 17] = torch.tensor([1., 0.])
    k[0, 0, 272:274] = torch.tensor([[1., 0.], [.8, .6]])
    v = torch.arange(338.).view(1, 1, 338, 1).expand_as(k)
    keys, values = compress(k, v, 337)
    torch.testing.assert_close(keys[..., -65, :], k[..., 272:274, :].mean(-2))
    assert values[0, 0, -65, 0] == 272.5


@pytest.mark.parametrize("length,capacity", [(64, 100), (337, 220), (512, 128), (4097, 200)])
def test_compact_storage_and_no_mutation(length, capacity):
    kv = torch.randn(2, 1, 2, length + 17, 8, dtype=torch.bfloat16)
    original = kv.clone()
    k, v = kv[..., :length, :]
    keys, values = compress(k, v, capacity)
    assert torch.equal(kv, original)
    for before, after in ((k, keys), (v, values)):
        assert after.shape == (1, 2, min(capacity, length), 8)
        assert after.dtype == before.dtype
        assert after.untyped_storage().nbytes() == after.numel() * after.element_size()
        assert torch.equal(before[..., :16, :], after[..., :16, :])
        assert torch.equal(before[..., -64:, :], after[..., -64:, :])


def test_too_small_budget_is_not_silently_exceeded():
    k = torch.ones(1, 1, 96, 8)
    with pytest.raises(ValueError, match="cannot reach"):
        compress(k, k, 80)
