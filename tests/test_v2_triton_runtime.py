import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from lla_bench import triton_runtime as runtime
from lla_bench.recurrence import _Replay, _run


def test_optional_backend(monkeypatch):
    monkeypatch.setenv("LLA_TRITON", "auto")
    assert runtime.prepare("cpu") == "torch"
    monkeypatch.setenv("LLA_TRITON", "1")
    with pytest.raises(RuntimeError, match="SM80"):
        runtime.prepare("cpu")
    monkeypatch.setenv("LLA_TRITON", "invalid")
    with pytest.raises(ValueError, match="LLA_TRITON"):
        runtime.prepare("cpu")


def test_rank_consensus_and_required_backend(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setattr(runtime, "_active", set())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.6.0"))
    monkeypatch.setattr(runtime, "check", lambda dev: None)
    monkeypatch.setenv("LLA_TRITON", "auto")
    assert runtime.prepare(device) == "triton-3.6.0" and runtime.enabled(device)
    monkeypatch.setenv("LLA_TRITON", "0")
    assert runtime.prepare(device) == "torch" and not runtime.enabled(device)
    monkeypatch.setattr(runtime.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runtime.dist, "get_rank", lambda: 0)
    control = object()
    monkeypatch.setattr(runtime.dist, "get_world_size", lambda group: 2)
    def gather(out, value, *, group):
        assert group is control
        out[:] = [value, "RuntimeError: failed on rank 1"]
    monkeypatch.setattr(runtime.dist, "all_gather_object", gather)
    monkeypatch.setenv("LLA_TRITON", "auto")
    assert runtime.prepare(device, group=control) == "torch" and not runtime.enabled(device)
    monkeypatch.setenv("LLA_TRITON", "1")
    with pytest.raises(RuntimeError, match="failed on rank 1"):
        runtime.prepare(device, group=control)


def _device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+ CUDA or Triton interpreter")
    return torch.device("cuda")


def test_streaming_and_grad_preflight():
    device = _device()
    with torch.inference_mode():
        runtime.check(device, **({"heads": 2, "groups": 1} if device.type == "cpu" else {}))


def test_two_replay_groups_with_outer_checkpoint():
    device = _device()
    torch.manual_seed(123)
    def sample(dim):
        return .1 * torch.randn(1, 1, 512, dim, device=device)
    inputs = [x.requires_grad_() for x in (sample(128).bfloat16(), sample(128).bfloat16(), sample(128),
                                          -sample(1).squeeze(-1).abs() * .01, sample(16).abs())]
    def replay(q, k, v, g, lam):
        rows, levels, states = [], (), ()
        for args in zip(*(x.split(256, dim=2) for x in (q, k, v, lam, g))):
            y, levels, *states = _Replay.apply(levels, 128, {}, True, *args, *states)
            rows.append(y)
        return torch.cat(rows, dim=2)

    ref = _run(*inputs, None, 128, True, False)
    got = checkpoint(replay, *inputs, use_reentrant=False)
    dy = torch.randn_like(ref)
    runtime._compare(got, ref, "Y")
    for tag, g, r in zip(("dQ", "dK", "dV", "dg", "dL"), torch.autograd.grad(got, inputs, dy),
                         torch.autograd.grad(ref, inputs, dy), strict=True):
        runtime._compare(g, r, tag)
