import pytest
import torch

from lla_bench.metrics import cache_compression_snapshot, summarize_compression
from lla_bench.model import HAttentionLM, HConfig
from lla_bench.recurrence import MatrixCache, weak_attention


def test_gated_recurrence_matches_pairwise_definition_across_chunk_boundaries():
    torch.manual_seed(17)
    t, h = 73, 2
    q, k = (torch.randn(1, h, t, 5) for _ in range(2))
    v = torch.randn(1, h, t, 3)
    decay = -torch.rand(1, h, t)
    weights = torch.rand(1, h, t, t.bit_length() + 1)
    # Direct causal reference, independent of tile partitioning or binary carries.
    expected = torch.zeros_like(v)
    for i in range(t):
        for j in range(i + 1):
            alpha = decay[:, :, j+1:i+1].sum(-1).exp()
            similarity = (q[:, :, i] * k[:, :, j]).sum(-1)
            expected[:, :, i] += ((alpha * similarity * weights[:, :, i, (i ^ j).bit_length()])
                                   .unsqueeze(-1) * v[:, :, j])
    cache = MatrixCache(1, h, 5, 3, t, "cpu")
    results = []
    with torch.no_grad():
        for a, b in zip((0, 7, 8, 26, 65), (7, 8, 26, 65, t)):
            results.append(weak_attention(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b], decay[:, :, a:b],
                                          weights[:, :, a:b], cache, tile=16))
    torch.testing.assert_close(torch.cat(results, 2), expected, atol=2e-5, rtol=1e-5)


def test_native_model_streaming_and_legacy_level_extension():
    cfg = HConfig(16, 4, 2, 32, 2, 3, 8, 2, 4, 1e-5, False, True, trained_levels=4, block_size=66)
    torch.manual_seed(5)
    model = HAttentionLM(cfg).eval()
    tokens = torch.randint(32, (1, 66))
    with torch.no_grad():
        full = model(tokens)
        model.set_cache()
        chunks = [model(tokens[:, a:b], torch.arange(a, b)) for a, b in [(0, 1), (1, 18), (18, 63), (63, 66)]]
        torch.testing.assert_close(torch.cat(chunks, 1), full, rtol=1e-4, atol=2e-5)
        row = cache_compression_snapshot(model, 66)
        assert row["dense_kv_bytes"] == 66 * 28 * 8 * 128 * 4
        assert row["live_matrices"] == 2 * 4 * (66).bit_count()
        assert row["kv_retention_ratio"] is None
        assert row["live_state_bytes"] == 2 * (2 * 4 * 3 * 8 * 4 + (32 + 12) * 4 * 4)
        model.reset_cache()
        torch.testing.assert_close(model(tokens[:, :1], torch.tensor([0])), full[:, :1], atol=2e-5, rtol=1e-4)
        second = cache_compression_snapshot(model, 1)
        model.reset_cache()
        with pytest.raises(ValueError, match="contiguous"):
            model(tokens[:, :1], range(1, 2))
        for expected, (a, b) in zip(chunks, [(0, 1), (1, 18), (18, 63), (63, 66)]):
            actual = model(tokens[:, a:b], range(a, b), lm_head_start=b-a if b < 66 else 0)
            torch.testing.assert_close(actual, expected[:, :0] if b < 66 else expected, rtol=0, atol=0)
        summary = summarize_compression([row, second])
        assert summary["live_state_byte_ratio"] == ((row["live_state_bytes"] + second["live_state_bytes"])
                                                    / (row["dense_kv_bytes"] + second["dense_kv_bytes"]))


@torch.no_grad()
def test_batched_tiles_preserve_live_states_across_million_token_carry():
    torch.manual_seed(37)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    count, length, heads = (1 << 20) - 1024, 1025, 4
    cached, serial = [MatrixCache(1, heads, 128, 64, count + length, device) for _ in range(2)]
    cached.count = serial.count = count
    serial.states.copy_(cached.states.normal_())
    q, k = (torch.randn(1, 1, length, 128, device=device) for _ in range(2))
    v = torch.randn(1, heads, length, 64, device=device)
    decay = -torch.rand(1, heads, length, device=device) * .01
    weights = torch.rand(1, heads, length, 22, device=device)

    actual = weak_attention(q, k, v, decay, weights, cached)
    expected = torch.cat([
        weak_attention(*(x[:, :, i:i + 128] for x in (q, k, v, decay, weights)), serial)
        for i in range(0, length, 128)
    ], dim=2)
    # Separate calls visit the live levels in ascending order after every tile.
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
    assert cached.count == serial.count == (1 << 20) + 1
    torch.testing.assert_close(cached.states[[0, 20]], serial.states[[0, 20]])
