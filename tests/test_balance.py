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


def test_stable_partition_all_sign_patterns():
    for n in range(2, 11):
        signs = (torch.arange(2**n)[:, None] >> torch.arange(n)) & 1
        signs = (2 * signs - 1).to(torch.int16)
        cuts = [(signs.eq(v).cumsum(-1) == n // 2).int().argmax(-1, keepdim=True) for v in (-1, 1)]
        cut = torch.maximum(*cuts)
        weights = torch.where(torch.arange(n) <= cut, -2 * signs * signs.gather(-1, cut), 1)
        ids = weights.argsort(dim=-1, descending=True, stable=True)[..., :n // 2]
        order, selected = balance._select(signs)
        assert torch.equal(order, ids)
        assert torch.equal(selected, weights.gather(-1, ids))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"))])
def test_walk_matches_original_operator_order(device, dtype):
    generator = torch.Generator(device=device).manual_seed(78)
    k, v = torch.randn(2, 1, 2, 256, 128, dtype=dtype, generator=generator, device=device)
    draws = torch.rand(1, 2, 1, 256, generator=generator, device=device)
    centered = k - k.mean(-2, keepdim=True)
    gram = (centered @ centered.transpose(-1, -2) / math.sqrt(128)).exp()
    gram *= v @ v.transpose(-1, -2) + 1e-8 + 0.025
    signs = torch.zeros_like(k[..., 0], dtype=torch.int16)
    signs[..., 0] = 1
    for i in range(1, 256):
        probability = 0.5 - 4 * (gram[..., i, :] * signs).sum(-1)
        signs[..., i] = 2 * (draws[..., 0, i] < probability) - 1
    assert torch.equal(signs, balance._walk(k, v, draws))
