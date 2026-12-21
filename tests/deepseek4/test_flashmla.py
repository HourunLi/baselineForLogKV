import sys
from types import SimpleNamespace

import pytest
import torch

from deepseek4 import flashmla
from deepseek4.attention import Geometry


def _reference(q, kv, indices, sm_scale, d_v, attn_sink):
    assert q.ndim == kv.ndim == indices.ndim == 3
    assert kv.shape[1:] == (1, 512) and q.shape[1:] == (64, 512)
    assert indices.shape[:2] == (q.size(0), 1) and indices.size(2) % 128 == 0
    assert indices.dtype == torch.int32 and q.dtype == kv.dtype == torch.bfloat16
    assert all(t.is_contiguous() for t in (q, kv, indices, attn_sink))
    assert d_v == 512 and sm_scale == 512**-0.5 and attn_sink.dtype == torch.float32
    ids = indices[:, 0]
    values = kv[ids.clamp_min(0), 0].float()
    logits = (q.float() @ values.transpose(1, 2)) * sm_scale
    logits.masked_fill_(ids[:, None] < 0, -torch.inf)
    sink = attn_sink[None, :, None].expand(q.size(0), -1, 1)
    probs = torch.cat((logits, sink), -1).softmax(-1)[..., :-1]
    return (probs @ values).to(q.dtype), None, None


@pytest.fixture
def mock_hopper(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    module = SimpleNamespace(flash_mla_sparse_fwd=_reference)
    monkeypatch.setitem(sys.modules, "flash_mla", module)
    flashmla._detect.cache_clear()
    yield module
    flashmla._detect.cache_clear()


def test_flashmla_layout_and_contract(mock_hopper):
    assert flashmla.get_flashmla("cpu", torch.bfloat16, Geometry()) is None
    assert flashmla.get_flashmla("cuda", torch.float32, Geometry()) is None
    assert flashmla.get_flashmla("cuda", torch.bfloat16, Geometry(heads=4)) is None
    prefill = flashmla._detect("cpu")
    assert prefill is not None
    q = torch.zeros(1, 3, 64, 1024, dtype=torch.bfloat16)[..., ::2]
    kv = torch.ones(1, 129, 1024, dtype=torch.bfloat16)[..., ::2]
    ids = torch.arange(129, dtype=torch.int32).expand(1, 3, -1)
    out = prefill(q, kv, ids, q.new_zeros(64))
    torch.testing.assert_close(out, torch.full_like(q, 129 / 130))


@pytest.mark.parametrize("error", [TypeError("no sink"), RuntimeError("requires SM100"), None])
def test_flashmla_incompatible_warns_once(mock_hopper, error):
    def unsupported(q, *args, **kwargs):
        if error:
            raise error
        return torch.zeros_like(q), None, None

    mock_hopper.flash_mla_sparse_fwd = unsupported
    with pytest.warns(RuntimeWarning, match="BF16 PyTorch") as caught:
        assert flashmla._detect("cpu") is None
        assert flashmla._detect("cpu") is None
    assert len(caught) == 1


def test_flashmla_missing(monkeypatch, mock_hopper):
    monkeypatch.setitem(sys.modules, "flash_mla", None)
    with pytest.warns(RuntimeWarning, match="FlashMLA unavailable"):
        assert flashmla.get_flashmla("cuda", torch.bfloat16, Geometry()) is None


def test_flashmla_preserves_failures(mock_hopper):
    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("probe OOM")

    mock_hopper.flash_mla_sparse_fwd = fail
    with pytest.raises(torch.cuda.OutOfMemoryError):
        flashmla._detect("cpu")

    def after_probe(q, *args, **kwargs):
        if q.size(0) != 2:
            raise RuntimeError("actual forward failed")
        return _reference(q, *args, **kwargs)

    mock_hopper.flash_mla_sparse_fwd = after_probe
    prefill = flashmla._detect("cpu")
    with pytest.raises(RuntimeError, match="actual forward failed"):
        prefill(torch.zeros(1, 3, 64, 512), torch.zeros(1, 2, 512), torch.zeros(1, 3, 2), torch.zeros(64))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="requires Hopper")
@torch.inference_mode()
def test_hopper_flashmla_against_dense():
    pytest.importorskip("flash_mla")
    prefill = flashmla.get_flashmla("cuda", torch.bfloat16, Geometry())
    assert prefill is not None
    q = torch.randn(1, 5, 64, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(1, 320, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(5, device="cuda", dtype=torch.int32)[:, None] + torch.arange(
        137, device="cuda", dtype=torch.int32)
    ids[0, 1:] = -1
    sink = torch.linspace(-3, 6, 64, device="cuda")
    actual = prefill(q, kv, ids[None], sink)
    expected = flashmla._prefill(_reference, q, kv, ids[None], sink)
    torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.005)
