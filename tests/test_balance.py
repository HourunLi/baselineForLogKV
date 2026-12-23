"""Fixed weighted-walk outputs and independent dense decode reference."""

import math

import pytest
import torch

from kvbench import balance


def test_weightedbw_fixture():
    # CPU result from ksheth96/BalanceKV 4ccee30, weightedbw, T=2, b=256.
    x = torch.arange(103 * 4, dtype=torch.float32).view(1, 1, 103, 4)
    k, v = (x % 17 - 8) / 16, (x % 19 - 9) / 32
    kc, vc = balance.compress(k, v, torch.Generator().manual_seed(42))
    keep = [9, 11, 13, 15, 17, 18, 27, 29, 31]
    scale = torch.tensor([4, 4, 4, 4, 4, 4, 4, 2, 2])[:, None] / 4
    for source, result, multiplier in [(k, kc, 1), (v, vc, scale)]:
        expected = source[:, :, 32:-32][:, :, keep] * multiplier
        assert torch.equal(result[:, :, 32:-32], expected)
        assert torch.equal(result[:, :, :32], source[:, :, :32])
        assert torch.equal(result[:, :, -32:], source[:, :, -32:])


@pytest.mark.parametrize("length", [1, 47, 64, 65, 67, 68, 128])
def test_no_overlap_and_compact_storage(length):
    k, v = torch.randn(2, 1, 2, 200, 8)[:, :, :, :length]
    kc, vc = balance.compress(k, v, torch.Generator().manual_seed(42))
    for source, result in [(k, kc), (v, vc)]:
        assert result.shape[2] == balance.retained(length)
        assert result.untyped_storage().nbytes() == result.numel() * result.element_size()
        if length <= 64:
            assert torch.equal(source, result)
    assert balance.retained(131072) == 32816
    assert balance.retained(1048576) == 262192


def test_tiled_walk_keeps_rng_and_balances_globally(monkeypatch):
    rng = torch.Generator().manual_seed(42)
    k, v = torch.randn(2, 1, 2, 777, 16, generator=rng).bfloat16()
    state = rng.get_state()
    expected = balance.compress(k, v, rng)
    end = rng.get_state()
    monkeypatch.setattr(balance, "_MAX_BLOCKS", 2)
    actual = balance.compress(k, v, rng.set_state(state))
    assert torch.equal(rng.get_state(), end)
    assert all(torch.equal(x, y) for x, y in zip(actual, expected))


@pytest.mark.parametrize("kept,rows", [(61, 3), (100, 1), (100, 7)])
def test_attention_bias_and_causal_continuation(monkeypatch, kept, rows):
    rng = torch.Generator().manual_seed(19)
    length = kept + 3 + rows
    k, v = torch.randn(2, 1, 2, length, 16, generator=rng)
    q = torch.randn(1, rows, 8, 16, generator=rng).transpose(1, 2)
    scores = q @ k.repeat_interleave(4, 1).transpose(2, 3) / 4
    if kept > 64:
        scores[..., 32:kept - 32] += math.log(4)
    future = torch.arange(length) > torch.arange(length - rows, length)[:, None]
    expected = scores.masked_fill(future, -torch.inf).softmax(-1) @ v.repeat_interleave(4, 1)
    monkeypatch.setattr(balance, "_MAX_SCORES", length * 8 * 2)
    torch.testing.assert_close(balance.attention(q, k, v, kept), expected)
