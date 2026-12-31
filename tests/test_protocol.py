import json
import os
import subprocess
import sys

import pytest
import torch
import yaml

from kvbench.budget import NAME


def preview_plan(*args):
    proc = subprocess.run(["bash", "majob.sh", f"configs/{NAME.lower()}_8b.yaml", *args, "--print-config"],
                          capture_output=True, text=True, env={**os.environ, "BASELINE_PYTHON": sys.executable})
    proc.check_returncode()
    plan = json.loads(proc.stdout)
    assert plan["weight_role"] == "base" and plan["checkpoint"] == plan["tokenizer"]
    assert plan["reference_config"]["protocol"] == "query_agnostic"
    return plan


def preview(*args):
    return preview_plan(*args)["stages"]


def test_p3_256k_budgets():
    targets = {40: 1648073088, 90: 2367266688, 170: 3517976448, 357: 5474874240, 680: 8061828480}
    for bprime, target in targets.items():
        plan = preview_plan("--p3-256k-bprime", str(bprime))
        row, = plan["stages"]
        assert plan["output"].endswith(f"/query_agnostic/base/p3_256k_b{bprime}")
        assert row["folder"] == "long256k/niah"
        assert row["benchmark"].split(",") == [
            "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
            "niah_multikey_3", "niah_multivalue", "niah_multiquery", "ruler_cwe", "ruler_fwe",
        ]
        assert row["lengths"] == [262144] and row["limit"] == 100
        assert row["config_overrides"]["block_size"] == 263168 and row["suffix_reserve"] == 1024
        assert row["config_overrides"]["rope_adjustments"]["factor"] == 8
        assert row["p3_256k_bprime"] == bprime and row["kv_budget_source"] == f"p3_256k_b{bprime}"
        assert row["kv_budget_bytes"] == target
        assert row["kv_capacity_per_layer"] == target // 147456
        assert row["projected_cache_bytes"] == row["kv_capacity_per_layer"] * 147456


@pytest.mark.parametrize("conflict", ["--main", "--lengths=128k", "--suites=ppl"])
def test_p3_rejects_stage_overrides(conflict):
    with pytest.raises(subprocess.CalledProcessError) as error:
        preview("--p3-256k-bprime", "357", conflict)
    assert error.value.returncode == 2


def test_p3_launcher_uses_only_eval_port(tmp_path):
    probe = tmp_path / "python"
    probe.write_text('#!/bin/bash\nif [[ $1 == -c ]]; then echo 1; else echo "$EVAL_MASTER_PORT"; fi\n')
    probe.chmod(0o755)
    cmd = ["bash", "majob.sh", "configs/kvzip_8b.yaml", "--p3-256k-bprime", "357"]
    env = dict(PATH=os.environ["PATH"], BASELINE_PYTHON=str(probe))
    for overrides, port in [({"EVAL_MASTER_PORT": "6002"}, "6002"), ({"MASTER_PORT": "65534"}, "65535"),
                            ({"NIAH_MASTER_PORT": "unused"}, "6001")]:
        assert subprocess.check_output(cmd, env=env | overrides, text=True).strip() == port
    assert subprocess.run(cmd, env=dict(env, EVAL_MASTER_PORT="65536")).returncode == 2


def test_main_and_long():
    main = preview("--main")
    assert [len(row["benchmark"].split(",")) for row in main] == [49, 20]
    assert all(row["limit"] is None and row["config_overrides"]["block_size"] == 33792 for row in main)
    rows = preview("--lengths", "32k,64k,128k,256k,512k,1m")
    assert len(rows) == 12
    combined = preview()
    assert combined == main + rows
    for row in combined:
        assert row["suffix_reserve"] == (1024 if row["folder"].endswith("niah") else 4352)
        assert row["suffix_reserve"] < row["kv_capacity_per_layer"]
    assert len({row["folder"] for row in combined}) == len(combined)
    assert preview("--suites", "ruler") == [row for row in rows if row["folder"].endswith("/niah")]
    for level, label in enumerate(("32k", "64k", "128k", "256k", "512k", "1m")):
        tasks = [r for r in rows if r["folder"].startswith(f"long{label}/")]
        assert len(tasks) == 2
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
        names += [f"{s}_{label}" for s in ("babilong", "long_ppl", "long_ppl_books", "longbench2")]
        if level < 4:
            names.append(f"infinitebench_{label}")
        assert len(tasks[1]["benchmark"].split(",")) == (13 if level < 3 else 12)
        assert sorted(names) == sorted(tasks[0]["benchmark"].split(","))
    assert preview("--lengths", "128k") == [r for r in rows if r["folder"].startswith("long128k/")]


def tiny_lm(tmp_path, monkeypatch):
    from dataclasses import asdict
    from tokenizers import Tokenizer, models, pre_tokenizers
    from kvbench._vendor.niahlogkv import eval as ev
    from kvbench._vendor.niahlogkv.litgpt.model import GPT
    from kvbench._vendor.niahlogkv.litgpt.config import Config
    from kvbench.adapter import install_backend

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
    budget = 5 * 192 * 512
    install_backend(ev, dict(kv_budget_bytes=budget, kv_capacity_per_layer=192, turn_reserve=32, suffix_reserve=64), {})
    lm = ev.LogKVLM(str(tmp_path), device="cpu", tokenizer_dir=str(tmp_path), config_overrides={"block_size": 512},
                     log_kv_B=8, log_kv_recent_size=16, log_kv_prefill_block=32, log_kv_second_order_scale=0.)
    for key, weight in original.state_dict().items():
        assert torch.equal(lm.model.state_dict()[key], weight.bfloat16())
    return lm, original.bfloat16(), budget


@torch.inference_mode()
def test_qwen3_gqa_prefill_continuation_and_reset(tmp_path, monkeypatch):
    from kvbench._vendor.niahlogkv import eval as ev
    from kvbench.adapter import snapshot

    lm, original, budget = tiny_lm(tmp_path, monkeypatch)
    tokens = torch.randint(3, 64, (267,))
    lm._set_eval_cache()
    # Entire causal prefill, prior to any eviction. Also exercise nonzero starting offsets inside a layer.
    lm._prefill_chunk = lambda: 83
    lm.reserve = 8
    got = lm._forward(tokens[:58], 0, 0)
    short = snapshot(lm.model, 58)
    assert short["replay_tokens"] == 0 and short["prefill_kept"] == 58
    assert short["persistent_cache_bytes"] == 5 * 66 * 512
    expected = original(tokens[None, :58])
    torch.testing.assert_close(got.float(), expected.float(), rtol=0.03, atol=0.035)
    output = lm._forward(tokens[58:60], 58, 0)
    assert output.shape == (1, 2, 64)
    if NAME != "TurboQuant":
        torch.testing.assert_close(output.float(), original(tokens[None, :60])[:, -2:].float(), rtol=.04, atol=.045)
    # Splitting a short prompt must match an explicit two-stage forward.
    lm._set_eval_cache()
    lm.suffix_tokens = 2
    split = lm._forward(tokens[:60], 0, 58)
    torch.testing.assert_close(split, output, rtol=0, atol=0)
    short = snapshot(lm.model, 60)
    assert short["document_tokens"] == short["prefill_kept"] == 58
    assert short["first_compressed_read"] == (58 if NAME == "TurboQuant" else None)

    lm._set_eval_cache()
    lm.suffix_tokens = 0
    scores = lm.score_forward(tokens, 260)
    assert scores.shape == (1, 8, 64) and scores.isfinite().all()
    point = snapshot(lm.model, 267)
    assert point["processed_tokens"] == 267
    if NAME == "TurboQuant":
        assert point["retained_slots"] == 267 * 5
        assert point["persistent_cache_bytes"] == 4 * 512 * 267 + 272 * 134
    else:
        assert point["retained_slots"] == 192 * 5
        assert point["persistent_cache_bytes"] == budget
    assert point["replay_tokens"] > 260
    assert point["first_compressed_read"] == 260
    lm.report_budget([point])
    assert lm.cache_budget["persistent_cache_bytes"] == point["persistent_cache_bytes"]
    lm._reset_eval_cache()
    assert all(b.attn.method_cache.processed_tokens == 0 for b in lm.model.transformer.h)

    # The shared label path skips the final input but scores the same post-compression question row.
    ctx, answer = tokens[:265].tolist(), int(tokens[265])
    lm.suffix_tokens = 5
    lm._set_eval_cache()
    ref = lm.score_forward(tokens[:266], 265)[0, 0].float().log_softmax(-1)
    expected_scores = ref[[answer, (answer + 1) % 64]]
    lm._reset_eval_cache()
    actual = lm._score_tokens(ctx, [answer], choices=[answer, (answer + 1) % 64])
    torch.testing.assert_close(torch.tensor([v for v, _ in actual]), expected_scores, rtol=0, atol=0)
    rec = lm.compression_metrics[-1]
    assert rec["processed_tokens"] == 265 and rec["appended_tokens"] == 5
    assert rec["first_compressed_read"] == rec["document_tokens"] == 260
    assert rec["replay_tokens"] == point["replay_tokens"]
    assert lm.ppl_metrics[-1]["forwarded_tokens"] == 0
    assert lm.ppl_metrics[-2]["forwarded_tokens"] == rec["processed_tokens"]
    coverage = ev._compression_coverage([dict(rec, task="choice")])["choice"]
    assert coverage["compressed_history"] == 1 and coverage["full_prefill_only"] == 0
    # A read on the unscored final input alone is not evidence of compression quality.
    last = dict(rec, task="choice", first_compressed_read=265, processed_tokens=266)
    assert ev._compression_coverage([last])["choice"]["compressed_history"] == 0


@torch.inference_mode()
def test_question_swap_keeps_document_cache(tmp_path, monkeypatch):
    from kvbench.adapter import snapshot

    lm = tiny_lm(tmp_path, monkeypatch)[0]
    doc = torch.randint(3, 64, (260,))
    saved = None
    for prefix, suffix in ((0, 3), (0, 11), (7, 5)):
        lm._set_eval_cache()
        lm.prefix_tokens, lm.suffix_tokens = prefix, suffix
        tokens = torch.cat((torch.full((prefix,), 19), doc, torch.full((suffix,), suffix)))
        prediction = lm._forward(tokens, 0, len(tokens) - 1)
        assert prediction.shape == (1, 1, 64) and prediction.isfinite().all()
        record = snapshot(lm.model, len(tokens))
        assert record["document_tokens"] == len(doc)
        assert record["document_slots"] == 5 * (192 - 64)
        assert record["first_compressed_read"] == len(doc) + prefix
        frozen = []
        for block in lm.model.transformer.h:
            cache = block.attn.method_cache
            frozen.extend(t[:, :, :cache.prefill_kept].clone() for t in (cache.k, cache.v))
        if saved is None:
            saved, first_prediction = frozen, prediction
        else:
            assert all(torch.equal(a, b) for a, b in zip(saved, frozen, strict=True))
            assert not torch.equal(prediction, first_prediction)


@torch.inference_mode()
def test_question_cannot_take_document_slots(tmp_path, monkeypatch):
    import pytest

    lm = tiny_lm(tmp_path, monkeypatch)[0]
    lm.suffix_tokens = 64
    with pytest.raises(ValueError, match="reserved"):
        lm._score_tokens([3] * 300, [5])


def test_job_local_checkpoint_identity(tmp_path, monkeypatch):
    import pytest
    from kvbench import runtime

    binary = tmp_path / "lit_model.pth"
    binary.write_bytes(b"first export")
    monkeypatch.setenv("BASELINE_PPL_SCRATCH", str(tmp_path))
    digest = runtime.checkpoint_sha256(binary)
    assert digest == runtime.file_sha256(binary)
    monkeypatch.setattr(runtime, "file_sha256", lambda p: pytest.fail("read the weights twice"))
    assert runtime.checkpoint_sha256(binary) == digest
    binary.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        runtime.checkpoint_sha256(binary)


def test_default_base_never_falls_back_to_cpt_or_another_tokenizer(tmp_path):
    import pytest
    from kvbench.run import select_checkpoint
    from kvbench._vendor.niahlogkv import eval as ev
    step = tmp_path / "step_5"
    step.mkdir()
    (step / "lit_model.pth").touch()
    (step / "tokenizer.json").touch()
    with pytest.raises(FileNotFoundError, match="pinned weights"):
        select_checkpoint(ev, tmp_path, tmp_path, explicit=False)
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        select_checkpoint(ev, tmp_path, tmp_path, explicit=True)
    (tmp_path / "tokenizer.json").touch()
    assert select_checkpoint(ev, tmp_path, tmp_path, explicit=True) == step
    (tmp_path / "lit_model.pth").touch()
    assert select_checkpoint(ev, tmp_path, tmp_path, explicit=False) == tmp_path
