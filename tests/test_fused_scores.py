"""Original broadcast attention is the reference for grouped and fused H2O scoring."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from h2okv import compressor


def _reference(q, k, v, step):
    b, h, t, d = q.shape
    kv, length = k.shape[1:3]
    queries = q.reshape(b, kv, h // kv, t, d)
    total = None
    outputs = []
    for start in range(0, t, step):
        x = (queries[..., start:start + step, :] @ k.transpose(-1, -2).unsqueeze(2)) / math.sqrt(d)
        mask = torch.ones(x.size(-2), length, device=q.device, dtype=torch.bool).triu_(length - t + start + 1)
        p = x.masked_fill(mask, torch.finfo(x.dtype).min).softmax(-1, dtype=torch.float32)
        outputs.append(p.to(v.dtype) @ v.unsqueeze(2))
        mass = p.sum(-2)
        total = mass if total is None else total + mass
    return torch.cat(outputs, 3).reshape_as(q), total.mean(2)


@pytest.mark.parametrize("rows", [1, 37])
def test_grouped_reuses_kv_and_matches_broadcast(monkeypatch, rows):
    torch.manual_seed(172)
    # Exactly representable dot products isolate grouping from GEMM reduction order.
    q = torch.randint(-1, 2, (2, rows, 8, 128)).transpose(1, 2).bfloat16()
    k, v = torch.randint(-1, 2, (2, 2, 2, 101, 128)).bfloat16()[:, :, :, :83]
    expected = _reference(q, k, v, 16)
    original_bmm = torch.bmm
    seen = []

    def bmm(left, right):
        seen.append(right.data_ptr())
        return original_bmm(left, right)

    monkeypatch.setattr(torch, "bmm", bmm)
    actual = compressor.attention_with_scores(q, k, v, "mean", 16)
    assert seen == [k.data_ptr(), v.data_ptr()] * math.ceil(rows / 16)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_probe_falls_back_with_warning_but_propagates_oom(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))

    def fail(_):
        raise failure

    monkeypatch.setitem(sys.modules, "h2okv.fused_scores", SimpleNamespace(probe=fail, normalize_and_sum=fail))
    failure = ImportError("missing Triton")
    with pytest.warns(RuntimeWarning, match="missing Triton"):
        assert compressor._fused_scores.__wrapped__(device) is None
    failure = torch.cuda.OutOfMemoryError()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        compressor._fused_scores.__wrapped__(device)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
                    reason="requires an SM80 GPU")
@pytest.mark.parametrize("rows,length", [(257, 257), (275, 4353), (256, 41963), (1, 41963)])
def test_sm80_outputs_scores_and_retained_positions(rows, length):
    device = torch.device("cuda", torch.cuda.current_device())
    assert compressor.score_backend(device) == "triton_sm80"
    rng = torch.Generator(device=device).manual_seed(27)
    q = torch.randn(1, 4, rows, 128, generator=rng, device=device).bfloat16()
    k, v = torch.randn(2, 1, 1, length + 7, 128, generator=rng, device=device).bfloat16()[:, :, :, :length]
    output, mass = compressor.attention_with_scores(q, k, v, "mean", 256)
    expected, scores = _reference(q, k, v, 256)
    torch.testing.assert_close(mass, scores, atol=1e-7, rtol=2e-5)
    assert (output.float() - expected.float()).norm() <= 0.01 * expected.float().norm()
    ids = torch.arange(length, device=device).view(1, 1, length)
    kept, = compressor.keep_heavy_hitters(mass, 32, 32, ids)
    reference, = compressor.keep_heavy_hitters(scores, 32, 32, ids)
    assert torch.equal(kept, reference)
