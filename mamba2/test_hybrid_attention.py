from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

import hybrid_attention as hybrid


def _layer(window=23, width=64, heads=8, groups=2):
    config = SimpleNamespace(n_embd=width, n_head=heads, n_query_groups=groups,
                             norm_eps=1e-5, block_size=window)
    return hybrid.HybridAttention(config).eval()


def _reference(layer, x):
    # Two explicit Megatron groups, each storing four query heads then K and V.
    h = F.rms_norm(x, (x.size(-1),), layer.norm.weight.float(), 1e-5)
    packed = F.linear(h, layer.qkv.weight.float()).unflatten(-1, (12, -1))
    q = packed[:, :, [0, 1, 2, 3, 6, 7, 8, 9]].transpose(1, 2)
    k = packed[:, :, [4] * 4 + [10] * 4].transpose(1, 2)
    v = packed[:, :, [5] * 4 + [11] * 4].transpose(1, 2)
    scores = (q @ k.transpose(-1, -2)) / q.size(-1) ** .5
    scores.masked_fill_(torch.ones(x.size(1), x.size(1), dtype=torch.bool).triu(1), -torch.inf)
    result = (scores.softmax(-1) @ v).transpose(1, 2).reshape_as(x)
    return x + F.linear(result, layer.proj.weight.float())


@torch.no_grad()
def test_packed_gqa_chunk_decode_and_reset():
    torch.manual_seed(713)
    layer = _layer()
    assert layer.cache_budget() == (0, 0)
    layer.reset_cache(2)
    assert set(layer.state_dict()) == {"norm.weight", "qkv.weight", "proj.weight"}
    buffers = (layer.k_cache, layer.v_cache)
    for lengths in ([8, 9, 4, 1, 1], [1, 3, 1]):
        for buffer in buffers:
            buffer.fill_(torch.nan)
        layer.reset_cache(2)
        assert layer.k_cache is buffers[0] and layer.v_cache is buffers[1]
        assert all(torch.isnan(buffer).all() for buffer in buffers)
        assert layer.cache_budget() == (5888, 0)
        x = torch.randn(2, sum(lengths), 64)
        expected = _reference(layer, x)
        actual = torch.cat([layer(chunk, cached=True) for chunk in x.split(lengths, 1)], 1)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(layer(x), expected, rtol=1e-5, atol=1e-6)
        assert layer.cache_budget() == (5888, sum(lengths) * 256)
        if sum(lengths) == 23:
            with pytest.raises(ValueError, match="window"):
                layer(x[:, :1], cached=True)
            assert layer.position == 23
    with pytest.raises(ValueError, match="reset_cache"):
        layer(x[:1], cached=True)
    layer.reset_cache(1)
    assert layer.cache_budget() == (2944, 0)


@torch.no_grad()
def test_flash_dispatch_and_1m_cache(monkeypatch):
    window = 1049600
    with torch.device("meta"):
        layer = _layer(window, 4096, 32, 8).bfloat16()
        layer.reset_cache(1)
        assert layer.cache_budget() == (4_299_161_600, 0)
        assert layer.qkv.weight.shape == (6144, 4096)
        x = torch.empty(1, 2048, 4096, dtype=torch.bfloat16)

    calls = []

    def flash(q, k, v, *, attn_mask, is_causal, enable_gqa):
        assert torch.backends.cuda.flash_sdp_enabled() and not torch.backends.cuda.math_sdp_enabled()
        assert enable_gqa and q.size(1) == 32 and k.size(1) == v.size(1) == 8
        assert k._base is layer.k_cache and v._base is layer.v_cache
        if attn_mask is not None:
            assert attn_mask.seq_len_q == q.size(2) and attn_mask.seq_len_kv == k.size(2)
        calls.append((q.size(2), k.size(2), is_causal, attn_mask is not None))
        return q

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    monkeypatch.setattr(F, "scaled_dot_product_attention", flash)
    layer(x, cached=True)
    layer.position = window - 2049
    monkeypatch.setattr(hybrid, "can_use_flash_attention", lambda params: False)
    with pytest.raises(RuntimeError, match="Flash SDPA"):
        layer(x, cached=True)
    assert layer.position == window - 2049
    monkeypatch.setattr(hybrid, "can_use_flash_attention", lambda params: True)
    layer(x, cached=True)
    layer(x[:, :1], cached=True)
    assert calls == [(2048, 2048, True, False), (2048, window - 1, False, True), (1, window, False, False)]
    assert layer.cache_budget() == (4_299_161_600, 4_299_161_600)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_bf16_vs_fp32(device):
    if device == "cuda" and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8):
        pytest.skip("requires CUDA SM80+")
    torch.manual_seed(713)
    layer = _layer(257, 1024).bfloat16()
    x = torch.randn(1, 257, 1024).bfloat16()
    expected = _reference(layer, x.float())
    layer.to(device)
    layer.reset_cache(1)
    layer.check_window()
    assert layer.position == 0
    got = torch.cat([layer(chunk, cached=True) for chunk in x.to(device).split([128, 127, 1, 1], 1)], 1)
    with pytest.raises(ValueError, match="empty"):
        layer.check_window()
    torch.testing.assert_close(got.cpu().float(), expected, atol=.025, rtol=.01)
