"""Document-time selector and whole-model BF16 allocation checks."""
from types import SimpleNamespace

import pytest
import torch

from kvbench.method import build, plan
from pyramidkv.kv_cache import causal_attention


def _model(layers, groups, dim, device="cpu"):
    cfg = SimpleNamespace(n_layer=layers, n_query_groups=groups, head_size=dim)
    qkv = SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16, device=device))
    block = SimpleNamespace(attn=SimpleNamespace(qkv=qkv))
    return SimpleNamespace(config=cfg, transformer=SimpleNamespace(h=[block] * layers))


@pytest.mark.parametrize("reserve", [1024, 4352])
def test_p3_pyramid_allocation(reserve):
    model = _model(36, 8, 128, device="meta")
    for i, target in enumerate((3233008512, 3984425856, 4731709824, 5474874240, 6222144384, 6222144384)):
        window = (32768 << i) + 1024
        spec = plan(window, target, 36, 8, 128, reserve)
        caps = spec["document_capacities"]
        assert len(caps) == 36 and caps == sorted(caps, reverse=True)
        assert 64 <= caps[-1] < caps[0] <= window - reserve
        caches = build(model, spec, reserve)
        assert [c.k.size(2) for c in caches] == [size + reserve for size in caps]
        assert sum(c.allocated_bytes for c in caches) == spec["allocated_bytes"]
        assert 0 <= target - spec["allocated_bytes"] < 4096


@torch.inference_mode()
def test_document_prefill_matches_existing_streaming_method():
    from pyramidkv.niah_cache import MatchedPyramid, ReferenceCache

    layers, groups, dim, reserve = 3, 2, 8, 32
    target = 3 * 152 * 64
    spec = plan(512, target, layers, groups, dim, reserve)
    caches = build(_model(layers, groups, dim), spec, reserve)
    assert sum(c.allocated_bytes for c in caches) == target
    old = MatchedPyramid(layers, 512 - reserve, target // 64 - layers * reserve)
    assert old.capacities == spec["document_capacities"]
    rng = torch.Generator().manual_seed(23)
    for i, cache in enumerate(caches):
        expected = ReferenceCache(i, old)
        # Cover overflow into the reserve, an oversized block, and a partial observation window.
        for n in (32, 48, 126, 9, 113):
            q = torch.randn(1, 4, n, dim, dtype=torch.bfloat16, generator=rng)
            k, v = torch.randn(2, 1, groups, n, dim, dtype=q.dtype, generator=rng)
            actual_y = cache.prefill(q, k, v, causal_attention)
            expected_y = expected(q, k, v)
            torch.testing.assert_close(actual_y, expected_y, rtol=.02, atol=.01)
            assert cache.length == expected.length <= old.capacities[i]
            assert torch.equal(cache.k[:, :, :cache.length], expected.k)
            assert torch.equal(cache.v[:, :, :cache.length], expected.v)
        storage = cache.k.data_ptr()
        cache.reset()
        assert cache.length == 0 and cache.k.data_ptr() == storage


@pytest.mark.parametrize("reserve", [32, 96, 256])
@torch.inference_mode()
def test_direct_gather_and_skipped_attention_preserve_tied_selection(reserve):
    # Exercise separate concat storage, overlapping K/V buffers and narrow top layers.
    groups, dim, capacity = 2, 16, 128
    target = (capacity + reserve) * groups * dim * 4
    spec = plan(1024, target, 1, groups, dim, reserve)
    cache, = build(_model(1, groups, dim), spec, reserve)
    rng = torch.Generator().manual_seed(9)
    key, value = cache.k[:, :, :0], cache.v[:, :, :0]
    for step, n in enumerate((128, 80, 80, 1, 9)):
        q = torch.randn(1, 8, n, dim, generator=rng, dtype=torch.bfloat16)
        if step == 1:
            q.zero_()  # Ties must keep exactly the same token positions.
        k, v = torch.randn(2, 1, groups, n, dim, generator=rng, dtype=q.dtype)
        key = torch.cat((key, k), dim=2)
        value = torch.cat((value, v), dim=2)
        need = step == 4
        expected = causal_attention(q, key, value) if need else None
        key, value = cache.selector.stream_evict(0, q, key, value) or (key, value)
        output = cache.prefill(q, k, v, causal_attention if need else None, need_output=need)
        if need:
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        else:
            assert output is None
        assert cache.length == capacity
        assert torch.equal(cache.k[:, :, :capacity], key)
        assert torch.equal(cache.v[:, :, :capacity], value)
        assert cache.k.data_ptr() != cache.v.data_ptr()
        assert cache.k.untyped_storage().nbytes() + cache.v.untyped_storage().nbytes() == target
