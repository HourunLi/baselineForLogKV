import os
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
import sys

import pytest
import torch

import triton_runtime as runtime
from nvidia_model import NvidiaConfig, NvidiaBlock, MambaLM


def _device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA SM80+ or the Triton interpreter")
    return torch.device("cuda")


def test_backend_consensus(monkeypatch):
    mixer = SimpleNamespace(use_triton=False)
    model = SimpleNamespace(config=NvidiaConfig(33792), transformer=SimpleNamespace(h=[SimpleNamespace(mixer=mixer)]))
    monkeypatch.setenv("MAMBA2_TRITON", "auto")
    assert runtime.prepare(model, "cpu") == "torch"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.6.0"))
    monkeypatch.setattr(runtime, "check", lambda dev: None)
    assert runtime.prepare(model, "cuda:0") == "triton-3.6.0"
    assert mixer.use_triton
    monkeypatch.setenv("MAMBA2_TRITON", "0")
    assert runtime.prepare(model, "cuda:0") == "torch"
    assert not mixer.use_triton
    monkeypatch.setenv("MAMBA2_TRITON", "auto")
    monkeypatch.setattr(runtime.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runtime.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(runtime.dist, "get_rank", lambda group: 0)
    def gather(values, local, group):
        values[:] = [local, (local[0], "worker failed")]
    monkeypatch.setattr(runtime.dist, "all_gather_object", gather)
    assert runtime.prepare(model, "cuda:0") == "torch"
    assert not mixer.use_triton
    monkeypatch.setenv("MAMBA2_TRITON", "1")
    with pytest.raises(RuntimeError, match="worker failed"):
        runtime.prepare(model, "cuda:0")


def test_preflight():
    device = _device()
    runtime.check(device, **({"groups": 1, "length": 65} if device.type == "cpu" else {}))


@torch.no_grad()
def test_cached_model_prefill_tail_and_decode(monkeypatch):
    device = _device()
    import triton_ssd
    torch.manual_seed(8)
    cfg = NvidiaConfig(256, 1, 64, 32, 1024, 64, 1, 128)
    model = MambaLM(cfg, block_class=NvidiaBlock).eval().bfloat16().to(device)
    other = deepcopy(model)
    other.transformer.h[0].mixer.use_triton = True
    inputs = torch.randint(0, 32, (1, 72), device=device)
    calls = []
    real = triton_ssd.mix
    def count(x, *args):
        calls.append(x.size(2))
        return real(x, *args)
    monkeypatch.setattr(triton_ssd, "mix", count)
    model.reset_cache()
    other.reset_cache()
    ptr = other.transformer.h[0].mixer.ssm_state.data_ptr()
    for start, end in [(0, 67), (67, 70), (70, 71), (71, 72)]:
        def run(net):
            return net(inputs[:, start:end], input_pos=range(start, end), input_pos_maxp1=end)
        y, got = run(model), run(other)
        a, b = model.transformer.h[0].mixer, other.transformer.h[0].mixer
        assert torch.equal(a.conv_state, b.conv_state) and b.ssm_state.data_ptr() == ptr
        runtime.compare(b.ssm_state, a.ssm_state, "state")
        torch.testing.assert_close(y, got, atol=.01, rtol=.01)
        assert model.cache_budget() == other.cache_budget() and other.position == end
    assert calls == [67, 1, 1]
    other.reset_cache()
    assert not b.ssm_state.count_nonzero() and not b.conv_state.count_nonzero()
