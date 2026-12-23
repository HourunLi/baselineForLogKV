import json
import os
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import yaml


def preview(*args):
    result = subprocess.check_output(["bash", "majob.sh", "configs/niah/qwen8b.yaml", "--print-config", *args],
                                     env={**os.environ, "H2O_PYTHON": sys.executable})
    return json.loads(result)


def test_8b_long_context_stages():
    plan = preview()
    assert plan["backend"] == "h2o" and plan["weight_role"] == "base"
    assert plan["output"].endswith("/ulysses-k48-p1024-hybrid")
    assert len(plan["stages"]) == 12
    rows = {row["folder"]: row for row in plan["stages"]}
    # Non-RoPE storage measured on Ulysses@4f39a5c1, H2O slots and byte compression.
    expected = [
        ("32k", 3244618368, 19801, 1.54), ("64k", 3991888512, 24829, 2.46),
        ("128k", 4739158656, 29858, 4.11), ("256k", 5486428800, 34886, 7.07),
        ("512k", 6233698944, 39915, 12.43), ("1m", 6233698944, 39915, 24.83),
    ]
    for i, (label, budget, slots, factor) in enumerate(expected):
        length = 32768 << i
        main, niah = rows[f"long{label}/main"], rows[f"long{label}/niah"]
        assert main["lengths"] == niah["lengths"] == [length]
        for row in (main, niah):
            assert row["limit"] == 100 and not row["optional"]
            assert row["config_overrides"]["block_size"] == length + 1024
            rope = row["config_overrides"]["rope_adjustments"]
            assert (rope or {}).get("factor", 1) == 2**i
            assert (row["kv_budget_bytes"], row["kv_capacity_per_layer"]) == (budget, slots)
        dense = (length + 1024) * 36 * 8 * 512
        allocated = 36 * 8 * (slots * 516 + 2048 * 512)
        assert 0 <= budget - allocated < 36 * 8 * 516
        assert round(dense / allocated, 2) == round(dense / budget, 2) == factor
        names = ["babilong", "long_ppl", "long_ppl_books", "niah_turns", "longbench2"]
        if length <= 262144:
            names.append("infinitebench")
        assert main["benchmark"].split(",") == [f"{name}_{label}" for name in names]
        ruler = niah["benchmark"].split(",")
        assert len(ruler) == (13 if length <= 131072 else 12)
        assert ("ruler_qa_squad" in ruler) == (length <= 131072)
        assert {"niah_single_1", "niah_multikey_1", "ruler_qa_hotpot"} <= set(ruler)


def test_v2_override_and_ultra_long_subset():
    legacy = preview("--lengths", "1m", "--suites", "books,infinitebench", "--logkv-budget-k", "48")
    assert legacy["output"].endswith("/logkv-v2-int8-k48")
    assert len(legacy["stages"]) == 1
    assert legacy["stages"][0]["benchmark"] == "long_ppl_books_1m"
    assert legacy["stages"][0]["kv_budget_bytes"] == 6225723792


def test_books_source_matches_ulysses_even_when_legacy_folder_exists(tmp_path, monkeypatch):
    from h2okv.full_eval_data import configure_ppl_sources

    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("LONG_PPL_BOOKS", "")
    monkeypatch.setenv("LONG_PPL_DATA", "")
    (tmp_path / "long_ppl_books/emozilla--pg19").mkdir(parents=True)
    configure_ppl_sources(32768)
    assert os.environ["LONG_PPL_BOOKS"] == str(tmp_path / "long_ppl_books_1m/emozilla--pg19")
    assert os.environ["LONG_PPL_DATA"] == str(tmp_path / "long_ppl_data/emozilla--pg19-test")


@pytest.fixture
def tiny_h2o(tmp_path, monkeypatch):
    pytest.importorskip("lm_eval")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from h2okv._vendor.niahlogkv import eval as ref
    from h2okv._vendor.niahlogkv.litgpt import Config, GPT
    from h2okv.niah_cache import install_backend

    torch.manual_seed(17)
    vocab = ["<unk>", "<bos>", "<eos>"] + [f"w{i}" for i in range(3, 64)]
    config = Config(name="tiny-qwen3", block_size=1024, vocab_size=64, padded_vocab_size=64,
                    n_layer=3, n_head=4, n_query_groups=2, n_embd=32, head_size=8, intermediate_size=64,
                    norm_qk=True, mlp_class_name="LLaMAMLP", norm_class_name="RMSNorm",
                    parallel_residual=False, bias=False)
    original = GPT(config)
    torch.save(original.state_dict(), tmp_path / "lit_model.pth")
    (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(asdict(config)))
    tokenizer = Tokenizer(models.WordLevel(dict(zip(vocab, range(64))), unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(
        dict(bos_token="<bos>", eos_token="<eos>", add_bos_token=False, tokenizer_class="Fast")))
    kwargs = dict(device="cpu", config_overrides={"block_size": 1024}, tokenizer_dir=str(tmp_path),
                  log_kv_B=8, log_kv_recent_size=16, log_kv_prefill_block=32, log_kv_second_order_scale=0.)
    monkeypatch.setattr(ref, "LogKVLM", ref.LogKVLM)
    monkeypatch.setattr(ref, "cache_compression_snapshot", ref.cache_compression_snapshot)
    target = 15_000
    install_backend(ref, "h2o", {}, dict(score_chunk_size=8, prefill_chunk_size=16, gqa_score_agg="mean"),
                    capacity_per_layer=55, target_cache_bytes=target)
    lm = ref.LogKVLM(str(tmp_path), **kwargs)
    assert torch.equal(lm.model.cos, original.cos.bfloat16())
    assert torch.equal(lm.model.sin, original.sin.bfloat16())
    for key, weight in original.state_dict().items():
        assert torch.equal(lm.model.state_dict()[key], weight.bfloat16())
    lm._set_eval_cache()
    return lm, config, target, vocab


def test_matched_cache_on_reference_requests(tiny_h2o):
    lm, config, target, vocab = tiny_h2o
    budget = lm.cache_budget
    bytes_per_entry = config.n_layer * config.n_query_groups * (2 * config.head_size * 2 + 4)
    assert 0 <= target - budget["persistent_cache_bytes"] < bytes_per_entry
    assert budget["prefill_chunk"] == 16
    assert budget["dense_reference_window_tokens"] == 1024
    assert budget["kv_byte_compression_factor"] == 1024 * 3 * 2 * 32 / budget["persistent_cache_bytes"]

    def storage():
        return {tensor.data_ptr(): tensor.untyped_storage().nbytes() for layer in lm.model.transformer.h
                for tensor in (layer.attn.h2o_cache._k, layer.attn.h2o_cache._v, layer.attn.h2o_cache.accumulated)}

    buffers = storage()
    assert sum(buffers.values()) == budget["persistent_cache_bytes"]
    prompt = " ".join(vocab[3:] * 12)
    request = SimpleNamespace(args=(prompt, {"max_gen_toks": 4, "do_sample": False}), task_name="test", doc_id=0)
    assert len(lm.generate_until([request])) == 1
    assert lm.compression_metrics[-1]["retained_slots"] < lm.compression_metrics[-1]["dense_slots"]
    assert len(lm.loglikelihood([SimpleNamespace(args=(prompt, " w4 w5"))])) == 1
    assert len(lm.loglikelihood_rolling([SimpleNamespace(args=(prompt,))])) == 1
    assert len(lm._generate_turns(prompt+"|w3|w5", "|", 2, "test").split("|")) == 2
    assert storage() == buffers


@pytest.mark.parametrize("length", [0, 63, 64, 1025])
def test_shared_choices_match_independent_forwards(tiny_h2o, length, monkeypatch):
    from h2okv._vendor.niahlogkv.eval import summarize_inference_metrics

    lm, config, _, _ = tiny_h2o
    context = "w3 " * length
    options = [" w4", " w5", " w4", " w6", " w4 w5"]
    requests = [SimpleNamespace(args=(context, answer)) for answer in options]
    expected = [lm.loglikelihood([req])[0] for req in requests]
    snapshots = lm.compression_metrics.copy()
    lm.compression_metrics.clear()
    lm.ppl_metrics.clear()
    calls = []
    forward = lm._forward

    def count(tokens, start, lm_head_start):
        calls.append(tokens.numel())
        return forward(tokens, start, lm_head_start)

    monkeypatch.setattr(lm, "_forward", count)
    assert lm.loglikelihood(requests) == expected
    assert lm.compression_metrics == snapshots
    assert calls == [min(max(length, 1) + n, config.block_size) for n in (1, 2)]
    summary = summarize_inference_metrics([], lm.ppl_metrics)["scoring"]
    assert summary["requests"] == 5 and summary["shared_choice_reuses"] == 3
    assert summary["input_tokens"] == sum(calls)
    assert summary["forward_time_s"] == lm.ppl_metrics[0]["forward_time_s"] + lm.ppl_metrics[4]["forward_time_s"]
