"""Offline checks of the published pure Megatron layout and the native SSD path."""
import argparse

import pytest
import torch
from torch.nn import functional as F

import nvidia_model as nv


def test_release_layout_and_bytes():
    with torch.device("meta"):
        model = nv.MambaLM(nv.NvidiaConfig(1049600), block_class=nv.NvidiaBlock).bfloat16()
        model.reset_cache()
    state = {nv._megatron_key(k): v for k, v in model.state_dict().items()}
    assert len(state) == 507
    assert sum(t.numel() for t in state.values()) == 8_236_999_680
    assert state["decoder.layers.55.mixer.in_proj.weight"].shape == (18560, 4096)
    assert state["decoder.layers.0.mixer.conv1d.weight"].shape == (10240, 1, 4)
    assert state["decoder.layers.0.mixer.D"].shape == (128,)
    assert state["output_layer.weight"].shape == (256000, 4096)
    assert model.cache_budget()["persistent_cache_bytes"] == 238_321_664


def _tiny_release():
    # Eight groups, two heads per group, four channels per head and three state coordinates.
    torch.manual_seed(5)
    def weight(*shape):
        return (.1 * torch.randn(*shape)).bfloat16()
    return {
        "embedding.word_embeddings.weight": weight(33, 32),
        "decoder.layers.0.norm.weight": weight(32) + 1,
        "decoder.layers.0.mixer.in_proj.weight": weight(192, 32),
        "decoder.layers.0.mixer.conv1d.weight": weight(112, 1, 4),
        "decoder.layers.0.mixer.conv1d.bias": weight(112),
        "decoder.layers.0.mixer.dt_bias": weight(16),
        "decoder.layers.0.mixer.D": weight(16),
        "decoder.layers.0.mixer.A_log": weight(16),
        "decoder.layers.0.mixer.norm.weight": weight(64) + 1,
        "decoder.layers.0.mixer.out_proj.weight": weight(32, 64),
        "decoder.final_norm.weight": weight(32) + 1,
        "output_layer.weight": weight(33, 32),
    }


def _reference(state, ids):
    # Independent per-token recurrence, with final norm and untied language head.
    s = {k: t.float() for k, t in state.items()}
    w = {k.removeprefix("decoder.layers.0.mixer."): t for k, t in s.items()}
    x = s["embedding.word_embeddings.weight"][ids]
    h = F.rms_norm(x, (32,), s["decoder.layers.0.norm.weight"], 1e-5)
    z, xbc, dt = F.linear(h, w["in_proj.weight"]).split([64, 112, 16], -1)
    xbc = F.conv1d(F.pad(xbc.transpose(1, 2), (3, 0)), w["conv1d.weight"], w["conv1d.bias"], groups=112)
    u, b, c = F.silu(xbc).transpose(1, 2).split([64, 24, 24], -1)
    carry = torch.zeros(ids.size(0), 16, 4, 3)
    rows = []
    for i in range(ids.size(1)):
        q = u[:, i].reshape(-1, 16, 4)
        step = F.softplus(dt[:, i] + w["dt_bias"])
        decay = torch.exp(-w["A_log"].exp() * step)
        key, read = (t[:, i].reshape(-1, 8, 3).repeat_interleave(2, 1) for t in (b, c))
        carry = carry * decay[..., None, None] + torch.einsum("bh,bhp,bhn->bhpn", step, q, key)
        y = torch.einsum("bhpn,bhn->bhp", carry, read) + w["D"][:, None] * q
        rows.append(y.flatten(1))
    y = torch.stack(rows, 1) * F.silu(z)
    y = F.rms_norm(y.unflatten(-1, (8, 8)), (8,), eps=1e-5).flatten(-2) * w["norm.weight"]
    x = x + F.linear(y, w["out_proj.weight"])
    return F.linear(F.rms_norm(x, (32,), s["decoder.final_norm.weight"], 1e-5), s["output_layer.weight"])


@torch.no_grad()
def test_megatron_load_and_chunked_logits(tmp_path, monkeypatch):
    config = nv.NvidiaConfig(100, 1, 32, 33, 64, 4, 8, 3)
    monkeypatch.setattr(nv, "NvidiaConfig", lambda block_size: config)
    state = _tiny_release()
    path = tmp_path / "model_optim_rng.pt"
    torch.save({"model": state, "args": argparse.Namespace(hidden_size=32)}, path)
    model = nv.load_nvidia_model(path, "cpu", 100)
    ids = torch.randint(33, size=(2, 71))
    reference = _reference(state, ids)
    assert not model.training
    assert model.lm_head.weight.dtype == torch.bfloat16
    torch.testing.assert_close(model(ids).float(), reference, atol=.045, rtol=.035)
    model.float()
    torch.testing.assert_close(model(ids), reference, atol=2e-5, rtol=2e-5)
    for lengths in ((1, 64, 6), (67, 3, 1)):
        model.reset_cache(2)
        start = 0
        rows = []
        for length in lengths:
            end = start + length
            rows.append(model(ids[:, start:end], input_pos=torch.arange(start, end), input_pos_maxp1=end))
            start = end
        torch.testing.assert_close(torch.cat(rows, 1), reference, atol=2e-5, rtol=2e-5)

    del state["decoder.layers.0.mixer.D"]
    bad_path = tmp_path / "incomplete.pt"
    torch.save({"model": state}, bad_path)
    with pytest.raises(ValueError, match="mixer.D"):
        nv.load_nvidia_model(bad_path, "cpu", 100)
