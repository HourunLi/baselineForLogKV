import json

import pytest
import torch
from litdata import TokensLoader
from litdata.streaming.writer import BinaryWriter
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from infini_attention.evaluation import cache_budget, snapshot
from infini_attention.model import InfiniLM
from infini_attention.train import make_optimizer, train


@pytest.fixture
def base(tmp_path):
    torch.manual_seed(11)
    torch.set_num_threads(1)
    folder = tmp_path / "base"
    cfg = Qwen3Config(hidden_size=32, num_hidden_layers=2, intermediate_size=48, head_dim=8,
                      num_attention_heads=4, num_key_value_heads=1, vocab_size=32,
                      max_position_embeddings=32, sliding_window=None)
    Qwen3ForCausalLM(cfg).save_pretrained(folder, max_shard_size="18KB")
    tok = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "tea": 2, "red": 3}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>",
                            bos_token="<eos>").save_pretrained(folder)
    return folder


@torch.no_grad()
@pytest.mark.parametrize("pre_rope", [False, True])
def test_transfer_causality_and_memory(base, pre_rope):
    dense = Qwen3ForCausalLM.from_pretrained(base).eval()
    model = InfiniLM.load_local(base, base=True, segment=4, dtype=torch.float32, pre_rope=pre_rope).eval()
    ids = torch.randint(32, (2, 17))
    for name, param in dense.named_parameters():
        torch.testing.assert_close(param, model.get_parameter(name), rtol=0, atol=0)
    for layer in model.model.layers:
        layer.memory_gate.fill_(-1000)
    torch.testing.assert_close(model(ids[:, :4]), dense(ids[:, :4]).logits)
    for layer in model.model.layers:
        layer.memory_gate.zero_()
    full = model(ids)
    changed = ids.clone()
    changed[:, 7:] = (changed[:, 7:] + 3) % 32
    torch.testing.assert_close(model(changed)[:, :7], full[:, :7])
    model.set_cache(batch=2)
    budget = cache_budget(model)
    outputs = []
    for a, b in ((0, 2), (2, 3), (3, 4), (4, 11), (11, 16), (16, 17)):
        outputs.append(model(ids[:, a:b], torch.arange(a, b)))
        assert cache_budget(model) == budget
        assert snapshot(model, b)["local_kv_slots"] == 4 * (b % 4)
        if b == 4:
            # Independent segment commit from dense Qwen K/V projections.
            layer = dense.model.layers[0]
            x = layer.input_layernorm(dense.model.embed_tokens(ids[:, :4]))
            cos, sin = dense.model.rotary_emb(x, torch.arange(4)[None])
            k = layer.self_attn.k_norm(layer.self_attn.k_proj(x).view(2, 4, 1, 8).transpose(1, 2))
            a1, a2 = k.chunk(2, dim=-1)
            rotated = k * cos[:, None] + torch.cat((-a2, a1), -1) * sin[:, None]
            if not pre_rope:
                k = rotated
            v = layer.self_attn.v_proj(x).view(2, 4, 1, 8).transpose(1, 2)
            phi = torch.nn.functional.elu(k) + 1
            cache = model.model.layers[0].cache
            torch.testing.assert_close(cache.m, torch.einsum("bhtk,bhtv->bhkv", phi, v))
            torch.testing.assert_close(cache.z[..., 0], phi.sum(2))
            if pre_rope:
                assert not torch.allclose(cache.m, (torch.nn.functional.elu(rotated) + 1).transpose(-1, -2) @ v)
    torch.testing.assert_close(torch.cat(outputs, dim=1), full)
    model.reset_cache()
    torch.testing.assert_close(model(ids[:, :3], torch.arange(3)), full[:, :3])
    model.reset_cache()
    with pytest.raises(ValueError, match="contiguous"):
        model(ids[:, :2], range(1, 3))
    for output, (a, b) in zip(outputs, ((0, 2), (2, 3), (3, 4), (4, 11), (11, 16), (16, 17))):
        actual = model(ids[:, a:b], range(a, b), lm_head_start=b-a if b < 17 else 0)
        torch.testing.assert_close(actual, output[:, :0] if b < 17 else output, rtol=0, atol=0)


def test_pre_rope_reads_and_backpropagate_across_segments(base):
    model = InfiniLM.load_local(base, base=True, segment=4, dtype=torch.float32, pre_rope=True).train()
    layer = model.model.layers[0]
    x = torch.randn(2, 8, 32, requires_grad=True)
    cos, sin = torch.ones(1, 8, 8), torch.zeros(1, 8, 8)
    # Uniform sign reversal preserves local QK^T. Memory Q and K must be
    # independent of position even if just the second segment is rotated.
    y = layer(x, cos, sin, 4)
    cos2 = cos.clone()
    cos2[:, 4:] *= -1
    torch.testing.assert_close(layer(x, cos2, sin, 4), y)
    y[:, 4:].sum().backward()
    assert x.grad[:, :4].abs().sum() > 0 and layer.memory_gate.grad.abs().sum() > 0
    ids = torch.randint(32, (1, 9))
    model.zero_grad()
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        loss = model(ids[:, :-1], targets=ids[:, 1:])
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(layer.memory_gate.grad).all()
    assert layer.memory_gate.grad.dtype == torch.float32


@torch.no_grad()
def test_eval_segment_override_preserves_checkpoint(base, tmp_path):
    folder = tmp_path / "cpt"
    model = InfiniLM.load_local(base, base=True, segment=4, dtype=torch.float32).eval()
    model.save_pretrained(folder)
    enlarged = InfiniLM.load_local(folder, segment=11, dtype=torch.float32).eval()
    assert json.loads((folder / "config.json").read_text())["infini_segment_length"] == 4
    assert InfiniLM.load_local(folder).config.infini_segment_length == 4
    for a, b in zip(model.parameters(), enlarged.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    tokens = torch.randint(32, (1, 25))
    expected = enlarged(tokens)
    enlarged.set_cache()
    parts = []
    for a, b in [(0, 4), (4, 9), (9, 14), (14, 22), (22, 23), (23, 25)]:
        parts.append(enlarged(tokens[:, a:b], torch.arange(a, b)))
        assert snapshot(enlarged, b)["local_kv_slots"] == 2 * (b % 11)
    torch.testing.assert_close(torch.cat(parts, dim=1), expected)


@pytest.mark.parametrize("pre_rope", [False, True])
def test_cpt_resume_export_and_harness(base, tmp_path, pre_rope):
    from lla_bench.eval import NativeLM
    from lm_eval.api.instance import Instance

    data = tmp_path / "data"
    data.mkdir()
    length = 16
    writer = BinaryWriter(str(data), chunk_size=32, item_loader=TokensLoader(block_size=length + 1))
    for i in range(20):
        writer.add_item(i, torch.randint(32, (length + 1,), dtype=torch.int32))
    writer.done()
    writer.merge()
    cfg = dict(context_length=length, segment_length=4, seed=42, num_workers=0, steps=2,
               global_batch_size=2, micro_batch_size=1, lr=0.001, min_lr=0.0006,
               warmup_steps=1, weight_decay=0.1, save_interval=1)
    if pre_rope:
        cfg.update(pre_rope=True, gate_lr=0.01)
    def run(root, **kwargs):
        return train(cfg, base, data, root, torch.device("cpu"), require_8b=False, **kwargs)

    full = run(tmp_path / "full")
    root = tmp_path / "resume"
    run(root, stop_after=1)
    final = run(root, resume=root / "step-1")
    report = json.loads((final / "training.json").read_text())
    assert report["input_tokens"] == 64 and report["resume_step"] == 1
    a, b = [InfiniLM.load_local(d, dtype=torch.float32) for d in (full, final)]
    for (name, x), y in zip(a.named_parameters(), b.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0, msg=name)
    assert torch.count_nonzero(a.model.layers[0].memory_gate)
    if pre_rope:
        assert report["gate_stats"]["std"] > 0
        gate_group = make_optimizer(a, cfg).param_groups[-1]
        assert gate_group["lr"] == cfg["gate_lr"] and gate_group["weight_decay"] == 0
        assert [id(p) for p in gate_group["params"]] == [id(l.memory_gate) for l in a.model.layers]
        small = InfiniLM.load_local(final)
        assert small.lm_head.weight.dtype == torch.bfloat16
        torch.testing.assert_close(small.model.layers[0].memory_gate, a.model.layers[0].memory_gate, rtol=0, atol=0)
    with pytest.raises(ValueError, match="position encoding"):
        InfiniLM.load_local(final, pre_rope=not pre_rope)
    assert not torch.equal(a.model.layers[0].self_attn.q_proj.weight,
                           Qwen3ForCausalLM.from_pretrained(base).model.layers[0].self_attn.q_proj.weight)
    harness = NativeLM(final, device="cpu", config_overrides={"block_size": 64, "rope_adjustments": {
        "original_max_seq_len": 32, "factor": 2, "beta_fast": 32, "beta_slow": 1}})
    def req(kind, args):
        return Instance(request_type=kind, doc={}, arguments=args, idx=0)
    context = "tea " * 8
    assert len(harness.loglikelihood([req("loglikelihood", (context, " red"))])) == 1
    assert len(harness.loglikelihood_rolling([req("loglikelihood_rolling", (context,))])) == 1
    assert len(harness.generate_until([req("generate_until", (context, {"max_gen_toks": 2, "until": []}))])) == 1


def test_formal_recipe_and_passes():
    from pathlib import Path
    import yaml
    from infini_attention.long_eval_plan import plan, SUITES
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/infini_cpt.yaml").read_text())
    assert cfg["steps"] * cfg["global_batch_size"] * cfg["context_length"] == 8388608000
    assert cfg["global_batch_size"] // (32 * cfg["micro_batch_size"]) == 4
    v2 = yaml.safe_load((Path(__file__).parents[1] / "configs/infini_cpt_v2.yaml").read_text())
    assert v2["pre_rope"] and v2["segment_length"] == 2048 and v2["steps"] == 4000
    assert v2["global_batch_size"] == 64 and v2["context_length"] == 32768
    assert v2["gate_lr"] > v2["lr"]
    passes = plan("32k,64k,128k,256k,512k,1m", ",".join(SUITES))
    for p in passes:
        assert p["config_overrides"]["block_size"] == p["length"] + 1024
        assert bool(p["config_overrides"].get("rope_adjustments")) == (p["length"] > 32768)
        assert ("ruler_qa_squad" in p["niah"]) == (p["length"] <= 131072)
        assert any(name.startswith("infinitebench_") for name in p["main"]) == (p["length"] <= 262144)


def test_needle_depth_counts_actual_tokens(base):
    from infini_attention.depth import depth_report
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    prompt = "tea One of the special magic numbers for tea is: 77. " + "red " * 120
    n = len(tokenizer.encode(prompt))
    task = "niah_single_1"
    rows, requests = [], []
    for i, cut in enumerate([0, 20]):
        rows.append(dict(doc_id=i, doc={"max_length": 1048576, "outputs": ["77"]},
                         arguments=[[prompt, {}]], prompt_hash="test", filter="none", **{"1048576": 1-i}))
        requests.append(dict(sample_id=f"rank0|global_req{i}|task={task}|doc={i}", original_prompt_len=n,
                             truncated_prompt_tokens=cut, prompt_len=n-cut))
    report = depth_report({"results": {"samples": {task: rows}},
                           "inference_metrics": {"generate_until": requests}}, tokenizer)
    buckets = report["by_task"][task]
    assert buckets["first_10_pct"] == buckets["first_third"] == {"n": 1, "correct": 1}
    assert buckets["needle_truncated"] == {"n": 1, "correct": 0}


@torch.no_grad()
def test_streamed_cpt_matches_hf_cast_with_fp32_gates_and_yarn(base, tmp_path):
    folder = tmp_path / "pre-rope"
    original = InfiniLM.load_local(base, base=True, segment=4, dtype=torch.float32, pre_rope=True)
    for layer in original.model.layers:
        layer.memory_gate.fill_(0.0123456)
    original.save_pretrained(folder, max_shard_size="18KB")
    yarn = dict(original_max_seq_len=32, factor=32, beta_fast=32, beta_slow=1)
    streamed = InfiniLM.load_local(folder, window=1024, yarn=yarn)
    reference = InfiniLM.from_pretrained(folder, config=streamed.config, local_files_only=True,
                                         torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    for dst, src in zip(reference.model.layers, original.model.layers, strict=True):
        dst.memory_gate = src.memory_gate
    for name, param in reference.named_parameters():
        torch.testing.assert_close(streamed.get_parameter(name), param, rtol=0, atol=0)
    torch.testing.assert_close(streamed.model.rotary_emb.inv_freq, reference.model.rotary_emb.inv_freq,
                               rtol=0, atol=0)
    ids = torch.randint(32, (1, 16))
    expected = reference(ids)
    streamed.set_cache()
    assert streamed(ids[:, :4], torch.arange(4), lm_head_start=4).shape == (1, 0, 32)
    actual = streamed(ids[:, 4:], torch.arange(4, 16))
    torch.testing.assert_close(actual, expected[:, 4:], rtol=0, atol=0)

    path = folder / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    index["weight_map"]["missing"] = next(iter(index["weight_map"].values()))
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="incomplete Infini shard"):
        InfiniLM.load_local(folder)


def test_pre_rope_mixed_precision_dispatch(monkeypatch):
    """Exercise Qwen norms, autocast, checkpoint replay and cached suffixes without requiring CUDA."""
    import infini_attention.model as adapter

    cfg = Qwen3Config(hidden_size=128, num_hidden_layers=1, intermediate_size=128, head_dim=128,
                      num_attention_heads=32, num_key_value_heads=8, vocab_size=32,
                      max_position_embeddings=32, sliding_window=None)
    cfg.infini_segment_length = 8
    cfg.infini_pre_rope = True
    model = InfiniLM(cfg)
    layer = model.model.layers[0]
    layer.fused = True
    calls = []
    reference = adapter.attend

    def observe(q, k, v, cos, sin, m, z, gate, **options):
        assert options.pop("fused")
        calls.append((q.dtype, q.shape[2], k.shape[2]))
        return reference(q, k, v, cos, sin, m, z, gate, **options, fused=False)

    monkeypatch.setattr(adapter, "attend", observe)
    ids = torch.arange(16).unsqueeze(0)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        loss = model(ids, targets=ids)
    loss.backward()
    assert calls == [(torch.float32, 8, 8)] * 4
    calls.clear()
    model.eval().bfloat16()
    layer.memory_gate = torch.nn.Parameter(layer.memory_gate.detach().float())
    model.set_cache()
    with torch.no_grad():
        for a, b in ((0, 7), (7, 8), (8, 16)):
            model(ids[:, a:b], range(a, b))
    assert calls == [(torch.bfloat16, 7, 7), (torch.bfloat16, 1, 8), (torch.bfloat16, 8, 8)]
