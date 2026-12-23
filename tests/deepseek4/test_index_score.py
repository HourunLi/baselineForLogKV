import pytest
import torch

from deepseek4 import index_score
from deepseek4.attention import Geometry


def test_unsupported_or_missing_triton(monkeypatch):
    q = torch.zeros(1, 2, 64, 128, dtype=torch.bfloat16)
    assert index_score.fused_index_score(q, q[:, 0], q[..., 0]) is None
    monkeypatch.setattr(index_score, "triton", None)
    monkeypatch.setattr(index_score, "_import_error", "missing", raising=False)
    index_score._backend.cache_clear()
    try:
        assert index_score.index_score_backend("cuda", torch.float32, Geometry()) == "torch"
        assert index_score.index_score_backend("cuda", q.dtype, Geometry(index_heads=4)) == "torch"
        with pytest.warns(RuntimeWarning, match="Fused CSA index unavailable") as caught:
            for _ in range(2):
                assert index_score.index_score_backend("cuda", q.dtype, Geometry()) == "torch"
        assert len(caught) == 1
    finally:
        index_score._backend.cache_clear()


def test_unsupported_gpu_skips_index_probe(monkeypatch):
    monkeypatch.setattr(index_score, "triton", object())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 6))
    with pytest.warns(RuntimeWarning, match="SM80 or SM90"):
        assert index_score._backend.__wrapped__(torch.device("cuda"), torch.bfloat16, 64, 128) == "torch"


@pytest.mark.parametrize("capability", [(8, 0), (9, 0)])
def test_index_probe_and_compile_fallback(monkeypatch, capability):
    from types import SimpleNamespace

    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *shape, device, dtype: zeros(*shape, dtype=dtype))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(index_score, "triton", SimpleNamespace(__version__="test"))
    monkeypatch.setattr(index_score, "TritonError", ValueError, raising=False)

    def launch(q, keys, w):
        raw = torch.einsum("bqhd,bkd->bqhk", q, keys)
        return torch.einsum("bqhk,bqh->bqk", raw.relu(), w).float()

    def missing_compiler(*args):
        raise FileNotFoundError("missing compiler")

    detect = index_score._backend.__wrapped__
    args = torch.device("cuda"), torch.bfloat16, 64, 128
    monkeypatch.setattr(index_score, "_launch", launch)
    assert detect(*args) == "triton-test"
    monkeypatch.setattr(index_score, "_launch", lambda *args: launch(*args) + 1)
    with pytest.warns(RuntimeWarning, match="failed the BF16 index score probe"):
        assert detect(*args) == "torch"
    monkeypatch.setattr(index_score, "_launch", missing_compiler)
    with pytest.warns(RuntimeWarning, match="missing compiler"):
        assert detect(*args) == "torch"


@pytest.mark.parametrize("queries,n", [(1, 64), (1, 131), (3, 131), (64, 8192)])
def test_fused_index_matches_bf16_einsums(queries, n):
    if index_score.triton is None:
        pytest.skip("Triton is not installed")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((8, 0), (9, 0)):
        pytest.skip("Requires SM80 or SM90")

    torch.manual_seed(14)

    def data(*shape):
        # Small integers make FP32 reductions exact even when the addition order changes.
        return torch.randint(-5, 6, shape, device="cuda").bfloat16()[..., ::2]

    iq = data(2, queries, 64, 256)
    keys = data(2, n, 256)
    weights = data(2, queries, 128)
    # ReLU before signed weighting, and the first BF16 rounding before cancellation.
    iq[0, 0].zero_()
    iq[0, 0, 0, :2] = iq.new_tensor([256, 3])
    iq[0, 0, 1, 0] = 256
    weights[0, 0, :2] = weights.new_tensor([1, -1])
    keys[0, 0, :2] = 1
    raw = torch.einsum("bqhd,bkd->bqhk", iq, keys)
    expected = torch.einsum("bqhk,bqh->bqk", raw.relu(), weights).float()
    assert expected[0, 0, 0].item() == 4
    actual = index_score.fused_index_score(iq, keys, weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
