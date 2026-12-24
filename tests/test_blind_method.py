import sys
from types import SimpleNamespace

import pytest
import torch

from kvbench.method import _flash_window, build, plan


def model(layers, groups, dim, device):
    weight = torch.empty(0, device=device, dtype=torch.bfloat16)
    layer = SimpleNamespace(attn=SimpleNamespace(qkv=SimpleNamespace(weight=weight)))
    cfg = SimpleNamespace(n_layer=layers, n_query_groups=groups, head_size=dim)
    return SimpleNamespace(config=cfg, transformer=SimpleNamespace(h=[layer] * layers))


@pytest.mark.parametrize("reserve", [1024, 4352])
def test_six_p3_allocations(reserve):
    reference = (89805792, 110678496, 131436384, 152079840, 172837344, 172837344)
    for level, layer_bytes in enumerate(reference):
        p = plan((32768 << level) + 1024, layer_bytes * 36, 36, 8, 128, reserve)
        caches = build(model(36, 8, 128, "meta"), p, reserve)
        slots = layer_bytes // 4096
        assert p["document_capacities"] == [slots - reserve] * 36
        assert p["sink_size"] == 4 and p["recent_window"] == slots - reserve - 4
        assert sum(c.allocated_bytes for c in caches) == p["allocated_bytes"] == slots * 36 * 4096
        assert all(c.k.shape == c.v.shape == (1, 8, slots, 128) for c in caches)


def oracle(q, k, v, recent=None):
    # Use the *entire* uncached history with absolute positions, including every discarded key.
    rows = torch.arange(k.size(2) - q.size(2), k.size(2), device=q.device)[:, None]
    cols = torch.arange(k.size(2), device=q.device)
    visible = cols <= rows
    if recent is not None:
        visible &= (cols < 4) | (rows - cols < recent)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=visible, enable_gqa=True)


@torch.inference_mode()
def test_causal_visibility_and_retained_post_rope_keys_across_wraps():
    p = plan(128, 2 * 16 * 4 * 14, 1, 2, 16, 3)
    cache, = build(model(1, 2, 16, "cpu"), p, 3)
    rng = torch.Generator().manual_seed(12)
    for chunks in ((1, 3, 7, 1, 5, 38, 2), (53, 4), (2, 50, 5)):
        cache.reset()
        q, k, v = [torch.randn(1, 57, heads, 16, dtype=torch.bfloat16, generator=rng).transpose(1, 2)
                   for heads in (8, 2, 2)]
        start = 0
        for n in chunks:
            end = start + n
            y = cache.prefill(q[:, :, start:end], k[:, :, start:end], v[:, :, start:end], oracle)
            expected = oracle(q[:, :, start:end], k[:, :, :end], v[:, :, :end], 7)
            torch.testing.assert_close(y, expected)
            keep = list(range(min(4, end))) + list(range(max(4, end - 7), end))
            assert cache.length == len(keep)
            assert torch.equal(cache.k[:, :, :cache.length], k[:, :, keep])
            assert torch.equal(cache.v[:, :, :cache.length], v[:, :, keep])
            start = end


def reference_flash(q, k, v, *, return_attn_probs, causal=False, window_size=(-1, -1)):
    # Model flash-attn's inclusive, bottom-right local bounds and actual LSE shape.
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    heads = q.size(1) // k.size(1)
    logits = (q @ k.repeat_interleave(heads, 1).transpose(-1, -2)) / q.size(-1) ** 0.5
    if causal:
        left, right = window_size
        cols = torch.arange(k.size(2))
        center = k.size(2) - q.size(2) + torch.arange(q.size(2))[:, None]
        logits.masked_fill_((cols < center - left) | (cols > center + right), -torch.inf)
    y = logits.softmax(-1) @ v.repeat_interleave(heads, 1)
    return y.transpose(1, 2), logits.logsumexp(-1), None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_flash_partition_merge(monkeypatch, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("Requires CUDA and flash-attn")
        dtype = torch.bfloat16
    else:
        monkeypatch.setitem(sys.modules, "flash_attn", SimpleNamespace(flash_attn_func=reference_flash))
        dtype = torch.float32
    # The two flash outputs are rounded to BF16 before the FP32 merge.
    tol = dict(atol=0.016, rtol=0.016) if device == "cuda" else {}
    generator = torch.Generator(device=device).manual_seed(42)
    for rows, keys, recent in ((7, 15, 9), (1, 14, 9), (8, 12, 1), (65, 204, 135)):
        q, k, v = [torch.randn(1, n, heads, 128, device=device, dtype=dtype, generator=generator).transpose(1, 2)
                   for n, heads in ((rows, 8), (keys, 2), (keys, 2))]
        torch.testing.assert_close(_flash_window(q, k, v, recent), oracle(q, k, v, recent), **tol)


@torch.inference_mode()
def test_sliding_view_across_rebases_and_full_suffix():
    from kvbench.adapter import LayerCache
    generator = torch.Generator().manual_seed(775)
    cache, = build(model(1, 2, 16, "cpu"), plan(128, 2 * 16 * 4 * 33, 1, 2, 16, 13), 13)
    layer = LayerCache(cache)
    q, k, v = [torch.randn(1, 84, h, 16, dtype=torch.bfloat16, generator=generator).transpose(1, 2)
               for h in (8, 2, 2)]
    original = cache.k.data_ptr(), cache.v.data_ptr()
    for need_output in (True, False):
        for chunks in ((20, 6, 6), (17, 8, 7, 6, 6), (20, 6, 1), (32, 8)):
            layer.reset()
            start = 0
            for n in chunks:
                end = start + n
                out = layer(q[:, :, start:end], k[:, :, start:end], v[:, :, start:end], need_output=need_output)
                if need_output:
                    expected = oracle(q[:, :, start:end], k[:, :, :end], v[:, :, :end], 16)
                    torch.testing.assert_close(out, expected)
                else:
                    assert out is None
                start = end
            if chunks == (20, 6, 6):
                assert cache.k.storage_offset() == 12 * 16
            layer.freeze()
            assert (cache.k.data_ptr(), cache.v.data_ptr()) == original
            layer(q[:, :, end:end+13], k[:, :, end:end+13], v[:, :, end:end+13])
            kept = [*range(4), *range(end - 16, end + 13)]
            assert cache.length == 33
            assert torch.equal(cache.k, k[:, :, kept])
            assert torch.equal(cache.v, v[:, :, kept])
