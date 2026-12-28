"""Offline Megatron Hybrid checks against explicit GQA and a token-by-token SSD."""
import io
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

import nvidia_model as nv
from test_hybrid_attention import _reference as dense_attention
from test_nvidia_model import _reference as recurrent_logits, _tiny_release


def test_published_layer_order_and_1m_budget():
    config = nv.HybridConfig(1049600)
    assert config.pattern == "M-M-M--M-M*-M-M-M-M--M*-M-M-M-M-M*--M-M-M-M-M*-M--M-M-M-"
    assert (config.n_head, config.n_query_groups) == (32, 8)
    with torch.device("meta"):
        model = nv.HybridLM(config).bfloat16()
        model.reset_cache()
    assert sum(p.numel() for p in model.parameters()) == 8_654_517_248
    budget = model.cache_budget()
    assert budget["recurrent_bytes"] == 102_137_856
    assert budget["kv_allocated_bytes"] == 4 * 2 * 1049600 * 8 * 128 * 2
    assert budget["persistent_cache_bytes"] == 17_298_784_256


@torch.no_grad()
def test_hybrid_release_and_chunked_logits(tmp_path, monkeypatch):
    # Place SSD last so its independent oracle can consume the two preceding residuals.
    config = nv.HybridConfig(100, 3, 32, 33, 64, 4, 8, 3, pattern="-*M", n_head=8, n_query_groups=2)
    monkeypatch.setattr(nv, "HybridConfig", lambda block_size: config)
    pure = _tiny_release()
    state = {k.replace("layers.0.", "layers.2."): v for k, v in pure.items()}

    def linear(name, rows, cols, norm=False):
        state[name + "._extra_state"] = io.BytesIO(b"opaque TE metadata")
        state[name + ".weight"] = (.08 * torch.randn(rows, cols)).bfloat16()
        if norm:
            state[name + ".layer_norm_weight"] = torch.rand(cols).bfloat16() + .5
        return state[name + ".weight"].float()

    fc = "decoder.layers.0.mlp.linear_fc1"
    qkv = "decoder.layers.1.self_attention.linear_qkv"
    up = linear(fc, 128, 32, True)
    down = linear("decoder.layers.0.mlp.linear_fc2", 32, 128)
    packed = linear(qkv, 48, 32, True)
    proj = linear("decoder.layers.1.self_attention.linear_proj", 32, 32)

    def load(name, weights):
        path = tmp_path / name
        torch.save({"model": weights}, path)
        return nv.load_nvidia_model(path, "cpu", 100, hybrid=True)

    model = load("valid.pt", state)
    ids = torch.randint(33, size=(1, 71))
    x = pure["embedding.word_embeddings.weight"][ids].float()
    h = F.rms_norm(x, (32,), state[fc + ".layer_norm_weight"].float(), 1e-5)
    x = x + F.linear(F.gelu(F.linear(h, up)), down)
    layer = SimpleNamespace(norm=SimpleNamespace(weight=state[qkv + ".layer_norm_weight"]),
                            qkv=SimpleNamespace(weight=packed), proj=SimpleNamespace(weight=proj))
    pure["embedding.word_embeddings.weight"] = dense_attention(layer, x).squeeze(0)
    expected = recurrent_logits(pure, torch.arange(71)[None])
    torch.testing.assert_close(model(ids).float(), expected, atol=.045, rtol=.035)
    model.float()
    torch.testing.assert_close(model(ids), expected, atol=2e-5, rtol=2e-5)
    for sizes in ([64, 6, 1], [1, 17, 53]):
        model.reset_cache()
        assert model.cache_budget()["kv_used_bytes"] == 0
        rows = []
        start = 0
        for chunk in ids.split(sizes, 1):
            end = start + chunk.size(1)
            rows.append(model(chunk, input_pos=torch.arange(start, end), input_pos_maxp1=end))
            start = end
        torch.testing.assert_close(torch.cat(rows, 1), expected, atol=2e-5, rtol=2e-5)
        assert model.cache_budget()["kv_used_bytes"] == 2 * 71 * 2 * 4 * 4

    with pytest.raises((ValueError, RuntimeError), match="shape|size mismatch|linear_qkv"):
        load("wrong-shape.pt", {**state, qkv + ".weight": state[qkv + ".weight"][:-1]})
    with pytest.raises(ValueError, match="linear_fc1"):
        load("missing.pt", {k: v for k, v in state.items() if k != fc + ".layer_norm_weight"})
    with pytest.raises(ValueError, match="unknown"):
        load("unknown.pt", {**state, "unknown._extra_state": torch.ones(1).bfloat16()})
