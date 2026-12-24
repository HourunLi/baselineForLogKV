from types import SimpleNamespace

import pytest
import torch

from kvbench.method import build, plan
from snapkv.compressor import StreamingSnapKV
from snapkv.kv_cache import CompressedKVCache, causal_attention


def model(layers, groups, dim, device):
    weight = torch.empty(0, device=device, dtype=torch.bfloat16)
    block = SimpleNamespace(attn=SimpleNamespace(qkv=SimpleNamespace(weight=weight)))
    return SimpleNamespace(config=SimpleNamespace(n_layer=layers, n_query_groups=groups, head_size=dim),
                           transformer=SimpleNamespace(h=[block] * layers))


@pytest.mark.parametrize("reserve", [1024, 4352])
def test_snapkv_allocation_matches_p3_with_fixed_suffix(reserve):
    # P3 registered buffers across 36 layers. Meta verifies storage without committing GiBs of RAM.
    for level, target in enumerate((3233008512, 3984425856, 4731709824, 5474874240, 6222144384, 6222144384)):
        row = plan((32768 << level) + 1024, target, 36, 8, 128, reserve)
        caches = build(model(36, 8, 128, "meta"), row, reserve)
        slots = target // 147456
        assert row["document_capacities"] == [slots - reserve] * 36
        assert all(cache.k.shape == cache.v.shape == (1, 8, slots, 128) for cache in caches)
        assert sum(cache.allocated_bytes for cache in caches) == row["allocated_bytes"] == slots * 147456


@torch.inference_mode()
@pytest.mark.parametrize("reserve", [4, 16])
def test_documents_match_streaming_snapkv_and_preserve_append_space(reserve):
    slots = 19 + reserve
    row = plan(128, slots * 2 * 16 * 4, 1, 2, 16, reserve)
    cache, = build(model(1, 2, 16, "cpu"), row, reserve)
    reference = CompressedKVCache(0, StreamingSnapKV(1, 19))
    rng = torch.Generator().manual_seed(112)
    blocks = [[torch.randn(1, h, n, 16, dtype=torch.bfloat16, generator=rng) for h in (6, 2, 2)]
              for n in (11, 8, 2, 14, 5)]
    for q, k, v in blocks:
        expected = reference(q, k, v)
        assert torch.equal(cache.prefill(q, k, v, causal_attention), expected)
        assert cache.length == reference.length <= 19
        assert torch.equal(cache.k[:, :, :cache.length], reference.k)
        assert torch.equal(cache.v[:, :, :cache.length], reference.v)
    cache.reset()
    assert not cache.length
    # An overflowing first block after reset must never read stale positions.
    first = [torch.cat(parts, dim=2) for parts in zip(*blocks)]
    reference.rewind()
    assert torch.equal(cache.prefill(*first, causal_attention), reference(*first))
    assert torch.equal(cache.k[:, :, :cache.length], reference.k)


def test_reserve_cannot_squeeze_out_the_observation_window():
    with pytest.raises(ValueError, match="window_size"):
        plan(128, 16 * 2 * 16 * 4, 1, 2, 16, 8)


@torch.inference_mode()
@pytest.mark.parametrize("reserve", [4, 16, 32])
def test_skipped_attention_still_compacts_tied_scores_and_preserves_suffix(reserve):
    # Exercise separate sources, rotation of the previous K and an oversized suffix.
    capacity, block, window = 19, 8, 8
    row = plan(128, (capacity + reserve) * 2 * 16 * 4, 1, 2, 16, reserve)
    cache, = build(model(1, 2, 16, "cpu"), row, reserve)

    def unused(*args):
        pytest.fail("unused final layer attention must not be computed")

    tags = torch.arange(capacity + 3 * block, dtype=torch.bfloat16)
    tags = tags.view(1, 1, -1, 1).expand(1, 2, -1, 16)
    retained = tags[:, :, :capacity]
    q = torch.zeros(1, 6, capacity, 16, dtype=torch.bfloat16)
    assert cache.prefill(q, retained, -retained, unused, need_output=False) is None
    # All older entries tie. Use the original sorted topk before chronological sorting.
    scores = torch.ones(1, 2, capacity + block - window, dtype=q.dtype)
    indices = scores.topk(capacity - window).indices.sort().values
    indices = indices.unsqueeze(-1).expand(-1, -1, -1, 16)
    for start in range(capacity, tags.size(2), block):
        incoming = tags[:, :, start:start + block]
        both = torch.cat((retained, incoming), dim=2)
        retained = torch.cat((both.gather(2, indices), incoming), dim=2)
        assert cache.prefill(q[:, :, :block], incoming, -incoming, unused, need_output=False) is None
        assert cache.length == capacity
        assert torch.equal(cache.k[:, :, :capacity], retained)
        assert torch.equal(cache.v[:, :, :capacity], -retained)
        assert cache.k.data_ptr() != cache.v.data_ptr()
        assert cache.k.untyped_storage().nbytes() + cache.v.untyped_storage().nbytes() == row["allocated_bytes"]
    cache.k[:, :, capacity:].fill_(1)
    cache.v[:, :, capacity:].fill_(2)
    assert torch.equal(cache.k[:, :, :capacity], retained)
    assert torch.equal(cache.v[:, :, :capacity], -retained)
