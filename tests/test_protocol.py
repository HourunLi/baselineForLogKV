import json
import os
import subprocess
import sys

import torch
import yaml

from kvbench.budget import NAME, TURNS_ONLY


def preview(*args):
    proc = subprocess.run(["bash", "majob.sh", f"configs/{NAME.lower()}_8b.yaml", *args, "--print-config"],
                          capture_output=True, text=True, env={**os.environ, "BASELINE_PYTHON": sys.executable})
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["weight_role"] == "base" and plan["checkpoint"] == plan["tokenizer"]
    return plan["stages"]


def test_main_and_long():
    main = preview("--main")
    assert [len(row["benchmark"].split(",")) for row in main] == ([1] if TURNS_ONLY else [49, 20])
    assert all(row["limit"] is None and row["config_overrides"]["block_size"] == 33792 for row in main)
    rows = preview()
    assert len(rows) == (6 if TURNS_ONLY else 12)
    for level, label in enumerate(("32k", "64k", "128k", "256k", "512k", "1m")):
        tasks = [r for r in rows if r["folder"].startswith(f"long{label}/")]
        assert len(tasks) == (1 if TURNS_ONLY else 2)
        for row in tasks:
            assert row["limit"] == 100 and row["lengths"] == [32768 << level]
            overrides = row["config_overrides"]
            assert overrides["block_size"] == (32768 << level) + 1024
            assert (overrides["rope_adjustments"] or {}).get("factor", 1) == 2**level
            if level == 2:
                assert row["kv_budget_bytes"] == 4731709824
            if NAME in ("CentroidKV", "KVzip", "CascadingKV"):
                assert 0 <= row["kv_budget_bytes"] - row["projected_cache_bytes"] < 36 * 8 * 514 * 8
        names = [f"niah_turns_{label}"]
        if not TURNS_ONLY:
            names += [f"{s}_{label}" for s in ("babilong", "long_ppl", "long_ppl_books", "longbench2")]
            if level < 4:
                names.append(f"infinitebench_{label}")
            assert len(tasks[1]["benchmark"].split(",")) == (13 if level < 3 else 12)
        assert sorted(names) == sorted(tasks[0]["benchmark"].split(","))
    assert preview("--lengths", "128k") == [r for r in rows if r["folder"].startswith("long128k/")]


@torch.inference_mode()
def test_qwen3_gqa_prefill_continuation_and_reset(tmp_path, monkeypatch):
    from dataclasses import asdict
    from tokenizers import Tokenizer, models, pre_tokenizers
    from kvbench._vendor.niahlogkv import eval as ev
    from kvbench._vendor.niahlogkv.litgpt.model import GPT
    from kvbench._vendor.niahlogkv.litgpt.config import Config
    from kvbench.adapter import install_backend, snapshot

    torch.manual_seed(42)
    cfg = Config(name="tiny-qwen3", block_size=512, vocab_size=64, padded_vocab_size=64,
                 n_layer=5, n_head=2, n_query_groups=1, n_embd=64, head_size=128,
                 rotary_percentage=1., intermediate_size=128, norm_qk=True, mlp_class_name="LLaMAMLP",
                 norm_class_name="RMSNorm", parallel_residual=False, bias=False)
    original = GPT(cfg).eval()
    torch.save(original.state_dict(), tmp_path / "lit_model.pth")
    (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    vocab = ["<unk>", "<bos>", "<eos>"] + [f"w{i}" for i in range(3, 64)]
    tok = Tokenizer(models.WordLevel(dict(zip(vocab, range(64))), unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(
        dict(bos_token="<bos>", eos_token="<eos>", add_bos_token=False, tokenizer_class="Fast")))
    monkeypatch.setattr(ev, "LogKVLM", ev.LogKVLM)
    monkeypatch.setattr(ev, "cache_compression_snapshot", ev.cache_compression_snapshot)
    budget = 5 * (192 * 512 + (256 if NAME == "CascadingKV" else 0))
    install_backend(ev, dict(kv_budget_bytes=budget, kv_capacity_per_layer=192, turn_reserve=32), {})
    lm = ev.LogKVLM(str(tmp_path), device="cpu", tokenizer_dir=str(tmp_path), config_overrides={"block_size": 512},
                     log_kv_B=8, log_kv_recent_size=16, log_kv_prefill_block=32, log_kv_second_order_scale=0.)
    for key, weight in original.state_dict().items():
        assert torch.equal(lm.model.state_dict()[key], weight.bfloat16())
    original.bfloat16()
    tokens = torch.randint(3, 64, (267,))
    lm._set_eval_cache()
    # Entire causal prefill, prior to any eviction. Also exercise nonzero starting offsets inside a layer.
    lm._prefill_chunk = lambda: 83
    lm.reserve = 8
    got = lm._forward(tokens[:58], 0, 0)
    expected = original(tokens[None, :58])
    torch.testing.assert_close(got.float(), expected.float(), rtol=0.03, atol=0.035)
    output = lm._forward(tokens[58:60], 58, 0)
    assert output.shape == (1, 2, 64)
    if NAME != "TurboQuant":
        torch.testing.assert_close(output.float(), original(tokens[None, :60])[:, -2:].float(), rtol=.04, atol=.045)
    lm._set_eval_cache()
    scores = lm.score_forward(tokens, 260)
    assert scores.shape == (1, 8, 64) and scores.isfinite().all()
    point = snapshot(lm.model, 267)
    assert point["processed_tokens"] == 267
    if NAME == "TurboQuant":
        assert point["retained_slots"] == 267 * 5
        assert point["persistent_cache_bytes"] == 4 * 512 * 267 + 272 * 134
    elif NAME == "BalanceKV":
        assert point["retained_slots"] == 5 * (64 + (260 - 64) // 4 + 7)
        assert point["persistent_cache_bytes"] == point["retained_slots"] * 512
    else:
        assert point["retained_slots"] == 192 * 5
        assert point["persistent_cache_bytes"] == budget
    if TURNS_ONLY:
        assert point["replay_tokens"] > 260
    lm.report_budget([point])
    assert lm.cache_budget["persistent_cache_bytes"] == point["persistent_cache_bytes"]
    lm._reset_eval_cache()
    assert all(b.attn.method_cache.processed_tokens == 0 for b in lm.model.transformer.h)
