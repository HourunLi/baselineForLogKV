"""V2 initialization, end-to-end teacher supervision and mixed-precision roundtrip."""
from dataclasses import replace
import json

import pytest
import torch
from torch.nn import functional as F

from lla_bench.model import HAttentionLM, HConfig
from lla_bench.student import convert, export_checkpoint
from lla_bench.v2_loss import chunked_distillation_loss


def qwen():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(hidden_size=32, num_hidden_layers=2, intermediate_size=48, head_dim=4,
                      num_attention_heads=8, num_key_value_heads=2, vocab_size=37, tie_word_embeddings=False,
                      sliding_window=None)
    return Qwen3ForCausalLM(cfg).eval().requires_grad_(False)


def test_v2_grouped_initialization_and_autocast():
    torch.manual_seed(42)
    teacher = qwen().bfloat16()
    model = convert(teacher, 32768, v2=True)
    assert model.config.v2 and model.config.trained_levels == 16
    assert {p.data_ptr() for p in model.parameters()}.isdisjoint(p.data_ptr() for p in teacher.parameters())
    model.float().train()
    assert teacher.dtype == torch.bfloat16
    layer = model.backbone.layers[0]
    attn = teacher.model.layers[0].self_attn
    mix = layer.mixer
    assert torch.equal(teacher.model.layers[0].mlp.up_proj.weight, layer.mlp.up_proj.weight)
    gate, value, key, query, dt, _ = mix.in_proj.weight.split([32, 32, 8, 8, 8, 8*16])
    q, k, v = [p.weight.float() for p in (attn.q_proj, attn.k_proj, attn.v_proj)]
    assert torch.equal(value, v.view(2, 4, -1).repeat_interleave(4, 0).flatten(0, 1))
    folded = q.view(2, 4, 4, 32).mean(1).flatten(0, 1)
    torch.testing.assert_close(query, F.normalize(folded, dim=1) * 2**0.5, rtol=.005, atol=1e-6)
    torch.testing.assert_close(key, F.normalize(k, dim=1) * 2**0.5, rtol=.005, atol=1e-6)
    torch.testing.assert_close(gate, F.normalize(q, dim=1), rtol=.005, atol=1e-6)
    torch.testing.assert_close(mix.out_proj.weight, attn.o_proj.weight.float() * v.norm() / 8**0.5,
                               rtol=.005, atol=1e-6)
    assert not dt.any() and not mix.conv1d.bias.any()
    assert (mix.conv1d.weight[..., -1] == 1).all() and not mix.conv1d.weight[..., :-1].any()
    rates = mix.A_log.exp() * F.softplus(mix.dt_bias)
    torch.testing.assert_close(rates[::4].reciprocal(), torch.tensor([32., 32768.]), rtol=1e-5, atol=1e-6)
    ids = torch.randint(37, (1, 137))
    teacher_hidden = teacher.model(input_ids=ids, use_cache=False).last_hidden_state
    residuals = []
    hook = layer.register_forward_pre_hook(lambda mod, args: residuals.append(args[0].dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        loss = model(ids, targets=ids, teacher_hidden=teacher_hidden, teacher_head=teacher.lm_head.weight)
    hook.remove()
    assert residuals == [torch.bfloat16]
    assert torch.isfinite(loss)
    loss.backward()
    for block in model.backbone.layers:
        for param in block.mixer.parameters():
            assert torch.isfinite(param.grad).all() and param.grad.abs().max() > 0
    assert all(param.grad is None for param in teacher.parameters())


@pytest.mark.parametrize("alpha,temp", [(0., 1.), (.5, 1.), (.7, 2.)])
def test_v2_chunked_kd_matches_dense_loss_and_gradients(alpha, temp):
    torch.manual_seed(30)
    hidden = torch.randn(2, 13, 7, requires_grad=True)
    weight = torch.randn(19, 7, requires_grad=True)
    t_hidden = torch.randn_like(hidden, requires_grad=True)
    t_weight = torch.randn_like(weight, requires_grad=True)
    targets = torch.randint(19, (2, 13))
    targets[0, :6] = -100
    valid = targets != -100
    loss = chunked_distillation_loss(hidden, weight, targets, t_hidden, t_weight, alpha, temp, chunk_size=5)
    logits = F.linear(hidden[valid], weight)
    teacher_logits = F.linear(t_hidden[valid], t_weight)
    kl = F.kl_div(F.log_softmax(logits / temp, -1), F.softmax(teacher_logits / temp, -1), reduction="batchmean")
    expected = alpha * temp**2 * kl + (1-alpha) * F.cross_entropy(logits, targets[valid])
    torch.testing.assert_close(loss, expected)
    expected_grads = torch.autograd.grad(expected, (hidden, weight))
    loss.backward()
    for param, grad in zip((hidden, weight), expected_grads):
        torch.testing.assert_close(param.grad, grad)
    assert t_hidden.grad is None and t_weight.grad is None


def test_v2_mixed_checkpoint_and_legacy_compatibility(tmp_path):
    torch.manual_seed(36)
    teacher = qwen()
    model = convert(teacher, 128, v2=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / name).write_text("{}")
    path = tmp_path / "v2"
    with torch.no_grad():
        for param in (model.backbone.layers[0].mixer.D, model.backbone.layers[0].mixer.L):
            param.fill_(1.00001)
    export_checkpoint(path, model.config, model.state_dict(), tmp_path, {"stage": "cpt"})
    cfg = HConfig.read(path / "config.json", 155)
    assert cfg == replace(model.config, block_size=155)
    loaded = HAttentionLM.load(path, cfg, "cpu", torch.bfloat16)
    for name, p in loaded.named_parameters():
        if name.endswith((".dt_bias", ".A_log", ".D", ".L")):
            assert p.dtype == torch.float32
            assert torch.equal(p, model.get_parameter(name))
        else:
            assert p.dtype == torch.bfloat16
    with torch.no_grad():
        ids = torch.randint(37, (1, 155))
        output = loaded(ids)
        loaded.set_cache()
        parts = [loaded(ids[:, a:b], range(a, b)) for a, b in ((0, 128), (128, 154), (154, 155))]
        torch.testing.assert_close(torch.cat(parts, 1), output, atol=0.004, rtol=0.015)

    legacy = convert(teacher, 128)
    path = tmp_path / "v1"
    export_checkpoint(path, legacy.config, legacy.state_dict(), tmp_path, {"stage": "cpt"})
    assert "v2" not in json.loads((path / "config.json").read_text())
    assert HConfig.read(path / "config.json", None) == legacy.config
    assert legacy.backbone.layers[0].mixer.out_proj.weight.count_nonzero() == 0


def test_v2_aligned_split_matches_sliced_recurrence_and_all_gradients():
    from lla_bench.recurrence import weak_attention

    torch.manual_seed(45)
    n = 512
    inputs = [torch.randn(1, 2, n, 8, dtype=torch.bfloat16) for _ in range(2)]
    inputs.extend((torch.randn(1, 8, n, 8), -torch.rand(1, 8, n), torch.rand(1, 8, n, 10)))
    for x in inputs:
        x.requires_grad_()
    reference = weak_attention(*inputs)
    actual = weak_attention(*inputs, split_training=True)
    grad = torch.randn_like(reference)
    assert torch.equal(actual, reference)
    for a, b in zip(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(reference, inputs, grad)):
        assert torch.equal(a, b)
