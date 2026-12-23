from types import SimpleNamespace

import pytest
import torch

from deepseek4 import sparse_attention
from deepseek4.attention import Attention, Geometry


def _reference(q, local, pool, ids, limits, sink):
    # Use the original BF16 evaluator, including joint normalization with the sink.
    attn = SimpleNamespace(g=Geometry(), sink=sink, training=False)
    end = local.size(1)
    pos = torch.arange(end - q.size(1), end, device=q.device)
    loc = pos[:, None] - torch.arange(min(128, end), device=q.device).flip(0)
    return Attention._torch_attention(attn, q, local, loc, pool, limits, ids, None)[0]


def test_sparse_probe_rejects_bad_output():
    state = torch.random.get_rng_state()
    sparse_attention._probe(_reference, "cpu")
    assert torch.equal(torch.random.get_rng_state(), state)

    def broken_decode(q, local, pool, ids, limits, sink):
        if q.size(1) == 1 and pool is not None and ids is None:
            return torch.zeros_like(q)
        return _reference(q, local, pool, ids, limits, sink)

    with pytest.raises(ValueError, match="HCA"):
        sparse_attention._probe(broken_decode, "cpu")


def test_sm80_dispatch_and_probe_failure(monkeypatch):
    get = sparse_attention.get_sparse_attention
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    assert get(device, torch.bfloat16, Geometry()) is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))
    assert get(device, torch.float32, Geometry()) is None
    assert get(device, torch.bfloat16, Geometry(window=64)) is None
    monkeypatch.setattr(sparse_attention, "triton", object())
    monkeypatch.setattr(sparse_attention, "TritonError", LookupError, raising=False)
    monkeypatch.setattr(sparse_attention, "_detect", sparse_attention._detect.__wrapped__)
    monkeypatch.setattr(sparse_attention, "_probe", lambda launch, device: None)
    assert get(device, torch.bfloat16, Geometry()) is sparse_attention._launch

    def reject(launch, device):
        raise ValueError("bad result")

    monkeypatch.setattr(sparse_attention, "_probe", reject)
    with pytest.warns(RuntimeWarning, match="bad result"):
        assert get(device, torch.bfloat16, Geometry()) is None

    def oom(launch, device):
        raise torch.cuda.OutOfMemoryError("probe OOM")

    monkeypatch.setattr(sparse_attention, "_probe", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        get(device, torch.bfloat16, Geometry())


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
                    reason="requires SM80")
@pytest.mark.parametrize("ratio,past,length", [
    (0, 0, 129),         # First eviction.
    (4, 0, 9),           # No closed block until the fourth token.
    (4, 2047, 5),        # Unordered top-512 across a block boundary.
    (4, 3071, 1),
    (128, 125, 7),       # First visible HCA block.
    (128, 8318, 5),      # HCA prefill crosses from 64 to 65 visible rows.
    (128, 1048575, 1),   # Full 1M history, just one decode query.
])
@torch.inference_mode()
def test_sm80_sparse_attention_matches_bf16(ratio, past, length):
    pytest.importorskip("triton")
    torch.manual_seed(42)
    q = torch.randn(1, length, 64, 512, device="cuda", dtype=torch.bfloat16)
    local = q.new_empty(1, min(128, past) + length, 512).normal_()
    sink = torch.linspace(-3, 8, 64, device="cuda")
    pool = ids = limits = None
    if ratio:
        count = (past + length) // ratio
        pool = q.new_empty(1, count, 512).normal_()
        limits = torch.arange(past + 1, past + length + 1, device="cuda", dtype=torch.int32) // ratio
        if ratio == 4:
            ids = torch.stack([
                torch.randperm(count, device="cuda", dtype=torch.int32)[:512] for _ in range(length)
            ])[None]

    expected = _reference(q, local, pool, ids, limits, sink)
    launch = sparse_attention.get_sparse_attention(q.device, q.dtype, Geometry())
    assert launch is not None
    actual = launch(q, local, pool, ids, limits, sink)
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
    # Online softmax changes the BF16 rounding order. Bound the error for every query and head.
    error = (actual.float() - expected.float()).norm(dim=-1)
    relative = error / expected.float().norm(dim=-1).clamp_min(1e-6)
    assert relative.max().item() < 0.03
