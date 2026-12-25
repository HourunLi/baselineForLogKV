import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from infini_attention import triton_runtime as runtime
from infini_attention.segment import attend


def _device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.device("cuda")
    pytest.skip("requires SM80+ or the Triton interpreter")


def test_fallback_and_consensus(monkeypatch):
    layers = [SimpleNamespace(), SimpleNamespace()]
    cfg = SimpleNamespace(infini_pre_rope=True, num_attention_heads=32, num_key_value_heads=8, head_dim=128)
    model = SimpleNamespace(config=cfg, model=SimpleNamespace(layers=layers))
    monkeypatch.setenv("INFINI_TRITON", "auto")
    assert runtime.prepare(model, "cpu") == "torch"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.6.0"))
    monkeypatch.setattr(runtime, "check", lambda device: None)
    assert runtime.prepare(model, "cuda:0") == "triton-3.6.0"
    assert all(layer.fused for layer in layers)
    monkeypatch.setenv("INFINI_TRITON", "0")
    assert runtime.prepare(model, "cuda:0") == "torch"
    assert not any(layer.fused for layer in layers)
    monkeypatch.setenv("INFINI_TRITON", "auto")
    monkeypatch.setattr(runtime.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runtime.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(runtime.dist, "get_world_size", lambda: 2)
    def gather(results, local):
        results[:] = [local, (local[0], "failed on worker 1")]
    monkeypatch.setattr(runtime.dist, "all_gather_object", gather)
    assert runtime.prepare(model, "cuda:0") == "torch"
    monkeypatch.setenv("INFINI_TRITON", "1")
    with pytest.raises(RuntimeError, match="failed on worker 1"):
        runtime.prepare(model, "cuda:0")


def test_preflight():
    device = _device()
    with torch.inference_mode():
        runtime.check(device, groups=1 if device.type == "cpu" else 8)


def test_gradient_through_checkpointed_segment_boundary():
    device = _device()
    n = 16
    rng = torch.Generator(device=device).manual_seed(511)
    q, k, v, cos, sin, m, z, gate = runtime.sample(device, n * 2, 1, rng, training=True)
    m.zero_()
    z.zero_()
    inputs = [x.requires_grad_() for x in (q, k, v, gate)]
    dy = torch.randn(1, 4, n, 128, device=device, dtype=torch.bfloat16, generator=rng)
    def run(fused):
        state = (m, z)
        with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
            for i in (0, n):
                sl = slice(i, i+n)
                out, *state = checkpoint(
                    attend, q[:, :, sl], k[:, :, sl], v[:, :, sl], cos[:, sl], sin[:, sl], *state, gate,
                    segment=n, dtype=dy.dtype, cached=False, fused=fused, use_reentrant=False, preserve_rng_state=False)
        return torch.autograd.grad(out, inputs, dy)
    for tag, a, b in zip(("dq", "dk", "dv", "dgate"), run(True), run(False), strict=True):
        runtime.compare(a, b, tag)
        if tag in ("dk", "dv"):
            assert a[:, :, :n].count_nonzero() > 0


@torch.no_grad()
def test_cached_segments_and_boundary_are_read_before_write():
    device = _device()
    rng = torch.Generator(device=device).manual_seed(42)
    q, k, v, cos, sin, m, z, gate = runtime.sample(device, 48, 1, rng, training=False)
    m.zero_()
    z.zero_()
    states = [(m, z), (m.clone(), z.clone())]
    for start, end in ((0, 11), (11, 15), (15, 16), (16, 32), (32, 33), (33, 48)):
        base = start // 16 * 16
        args = (q[:, :, start:end], k[:, :, base:end], v[:, :, base:end], cos[:, base:end], sin[:, base:end])
        old = [x.clone() for x in states[1]]
        ys = [attend(*args, *s, gate, segment=16, cached=True, dtype=q.dtype, fused=bool(j))[0]
              for j, s in enumerate(states)]
        runtime.compare(*ys, "stream")
        for tag, a, b, last in zip(("M", "z"), *states, old, strict=True):
            runtime.compare(a, b, tag)
            if end % 16:
                assert torch.equal(last, b)
