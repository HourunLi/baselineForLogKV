from types import SimpleNamespace

import pytest
import torch

from h2okv.compressor import H2OCompressor
from h2okv.kv_cache import CompressedKVCache
from kvbench.method import build, plan


def model(layers, groups, dim, device):
    weight = torch.empty(0, device=device, dtype=torch.bfloat16)
    layer = SimpleNamespace(attn=SimpleNamespace(qkv=SimpleNamespace(weight=weight)))
    cfg = SimpleNamespace(n_layer=layers, n_query_groups=groups, head_size=dim)
    return SimpleNamespace(config=cfg, transformer=SimpleNamespace(h=[layer] * layers))


@pytest.mark.parametrize("reserve", [1024, 4352])
def test_h2o_six_p3_allocations(reserve):
    # Ulysses P3 registered buffers per layer, excluding shared RoPE.
    reference = (89805792, 110678496, 131436384, 152079840, 172837344, 172837344)
    for level, layer_bytes in enumerate(reference):
        target = layer_bytes * 36
        p = plan((32768 << level) + 1024, target, 36, 8, 128, reserve)
        caches = build(model(36, 8, 128, "meta"), p, reserve)
        slack = max(2048, reserve)
        capacity = (layer_bytes - 8 * 512 * slack) // (8 * 516)
        assert p["document_capacities"] == [capacity] * 36
        assert p["recent_window"] == capacity // 2
        assert 0 <= target - p["allocated_bytes"] < 36 * 8 * 516
        assert sum(c.allocated_bytes for c in caches) == p["allocated_bytes"]
        for c in caches:
            assert c.k.shape == c.v.shape == (1, 8, capacity + slack, 128)
            assert c.scores.shape == (1, 8, capacity) and c.scores.dtype == torch.float32


@torch.inference_mode()
def test_document_matches_streaming_h2o_before_freeze_and_after_reset():
    target = 2 * (17 * 516 + 2048 * 512)
    p = plan(33792, target, 1, 2, 128, 1024)
    cache, = build(model(1, 2, 128, "cpu"), p, 1024)
    pointers = [t.data_ptr() for t in (cache.k, cache.v, cache.scores)]
    rng = torch.Generator().manual_seed(40)
    for _ in range(2):
        cache.reset()
        cache.scores.fill_(float("nan"))
        reference = CompressedKVCache(0, H2OCompressor(max_capacity_prompt=17, window_size=8,
                                                       score_chunk_size=256, streaming=True), stream_chunk_size=2048)
        for n in (3, 14, 257, 5, 1):
            q, k, v = [torch.randn(1, n, heads, 128, dtype=torch.bfloat16, generator=rng).transpose(1, 2)
                       for heads in (8, 2, 2)]
            expected = reference(q, k, v)
            actual = cache.prefill(q, k, v, None)
            assert torch.equal(actual, expected)
            assert cache.length == reference.length
            assert torch.equal(cache.k[:, :, :cache.length], reference.k)
            assert torch.equal(cache.v[:, :, :cache.length], reference.v)
            assert torch.equal(cache.scores[:, :, :cache.length], reference.scores)
        assert pointers == [t.data_ptr() for t in (cache.k, cache.v, cache.scores)]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@torch.inference_mode()
def test_one_buffer_compaction_keeps_exact_old_topk_ties_and_recent_rows(device, monkeypatch):
    target = 2 * (17 * 516 + 4352 * 512)
    p = plan(33792, target, 1, 2, 128, 4352)
    cache, = build(model(1, 2, 128, device), p, 4352)
    generator = torch.Generator(device=device).manual_seed(27)
    gather = torch.gather
    sizes = []

    def track(src, dim, index, *, out):
        sizes.append(out.size(2))
        return gather(src, dim, index, out=out)

    monkeypatch.setattr(torch, "gather", track)
    for extra in (1, 257, 2048):
        end = 17 + extra
        for x in (cache.k, cache.v):
            x[:, :, :end].normal_(generator=generator)
        scores = torch.randint(0, 3, (1, 2, end), generator=generator, device=device).float()
        indices = scores[..., :-8].topk(9).indices.sort().values
        keep = torch.cat((indices, torch.arange(end - 8, end, device=device).expand(1, 2, -1)), dim=2)
        rows = keep.unsqueeze(-1).expand(-1, -1, -1, 128)
        expected = cache.k.gather(2, rows), cache.v.gather(2, rows), scores.gather(2, keep)
        old_key, old_scores = cache.k.data_ptr(), cache.scores.data_ptr()
        cache._compact(scores)
        assert cache.length == 17
        assert cache.v.data_ptr() == old_key and cache.scores.data_ptr() == old_scores
        assert sizes == [9, 9, 9]  # only heavy rows use indexed reads
        sizes.clear()
        buffers = cache.k, cache.v, cache.scores
        assert sum(x.untyped_storage().nbytes() for x in buffers) == p["allocated_bytes"]
        for x, y in zip(buffers, expected):
            assert torch.equal(x[:, :, :17], y)


@torch.inference_mode()
def test_score_only_prefill_skips_pv_but_preserves_every_cache_update(monkeypatch):
    target = 2 * (17 * 516 + 2048 * 512)
    p = plan(33792, target, 1, 2, 128, 1024)
    full, lean = [build(model(1, 2, 128, "cpu"), p, 1024)[0] for _ in range(2)]
    generator = torch.Generator().manual_seed(83)
    calls = []
    bmm = torch.bmm

    def track(lhs, rhs):
        calls.append(rhs.data_ptr())
        return bmm(lhs, rhs)

    monkeypatch.setattr(torch, "bmm", track)
    for n in (7, 263, 1):
        q, k, v = [torch.randn(1, n, h, 128, dtype=torch.bfloat16, generator=generator).transpose(1, 2)
                   for h in (8, 2, 2)]
        blocks = (n + 255) // 256
        assert full.prefill(q, k, v, None).shape == q.shape
        assert calls == [full.k.data_ptr(), full.v.data_ptr()] * blocks
        calls.clear()
        assert lean.prefill(q, k, v, None, need_output=False) is None
        assert calls == [lean.k.data_ptr()] * blocks
        calls.clear()
        assert full.length == lean.length
        for field in ("k", "v", "scores"):
            assert torch.equal(getattr(full, field)[:, :, :full.length], getattr(lean, field)[:, :, :lean.length])
