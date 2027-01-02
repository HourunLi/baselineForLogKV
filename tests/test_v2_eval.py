"""V2 training/evaluation handoff, without a shared checkpoint or ModelArts."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from lla_bench import budget
from lla_bench.model import HAttentionLM, HConfig, MixerCache
from lla_bench.student import export_checkpoint, file_hash


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def report():
    recipe = yaml.safe_load((ROOT / "configs/lla_8b_v2_train.yaml").read_text())
    teacher = {file: "a" * 64 for file in ("model.safetensors", "config.json", "tokenizer.json",
                                         "tokenizer_config.json")}
    plan = dict(index_sha256="b" * 64, selection_sha256="c" * 64, stages={}, required_blocks=150528,
                total_blocks=863699, validation_blocks=128)
    records = {}
    for name, stage in recipe["stages"].items():
        window, steps, batch = stage["window"], stage["steps"], stage["global_batch_size"]
        tokens = window * batch * steps
        counts = dict(steps=steps, global_batch_size=batch, input_tokens=tokens)
        plan["stages"][name] = dict(counts, window=window, blocks=tokens // 32768)
        records[name] = dict(counts, sequence_length=window, last_loss=1.0, gpu_hours=10)
    return dict(recipe=recipe, teacher_sha256=teacher, version=2, stage="cpt", actual_steps=4000,
                training_stages=records, data_plan=plan, total_input_tokens=4932501504)


def test_v2_rejects_reordered_stages(report):
    recipe = report["recipe"]
    recipe["stages"] = dict(reversed(recipe["stages"].items()))
    with pytest.raises(ValueError, match="recipe"):
        budget.verify_v2_recipe(recipe)


@pytest.mark.parametrize("path,value", [
    ("version", 1), ("actual_steps", 1), ("recipe.stages.cpt.steps", 20),
    ("training_stages.kd.input_tokens", 42), ("training_stages.align4k.last_loss", float("nan")),
    ("teacher_sha256.model.safetensors", "missing"), ("data_plan.selection_sha256", "missing"),
    ("data_plan.total_blocks", 150528), ("data_plan.stages.align32k.blocks", 1),
])
def test_v2_rejects_incomplete_runs(report, path, value):
    row = report
    while "." in path and path not in row:
        key, path = path.split(".", 1)
        row = row[key]
    row[path] = value
    with pytest.raises(ValueError, match="V2"):
        budget.verify_v2_report(report)


def test_v2_handoff_and_scoring(tmp_path, report, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from lla_bench.eval import NativeLM

    tok = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="[EOS]").save_pretrained(tmp_path)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        report["teacher_sha256"][name] = file_hash(tmp_path / name)
    cfg = HConfig(16, 2, 1, 64, 1, 8, 8, 1, 4, 1e-6, False, True,
                  trained_levels=16, student=True, mlp_width=32, v2=True)
    folder = tmp_path / "cpt"
    export_checkpoint(folder, cfg, HAttentionLM(cfg).state_dict(), tmp_path, report)
    with pytest.raises(ValueError, match="Qwen3-8B"):
        budget.verify_ulysses_checkpoint(folder, v2=True)
    monkeypatch.setattr(budget, "QWEN8B", replace(cfg, v2=False))
    with pytest.raises(ValueError, match="Qwen3-8B"):
        budget.verify_ulysses_checkpoint(folder)
    stamp = budget.verify_ulysses_checkpoint(folder, v2=True)
    monkeypatch.setenv("LLA_V2_MANIFEST", stamp)
    monkeypatch.setenv("LLA_ULYSSES", "v2")
    lm = NativeLM(folder, "cpu", dict(block_size=1049600))
    assert lm.single_driver and lm.checkpoint_source["recipe"] == report["recipe"]
    score, _ = lm._score_tokens([2, 2], [2, 1])
    assert -float("inf") < score <= 0
    assert lm.cache_budget["target_cache_bytes"] == 6222144384
    prediction, = lm.generate_until([SimpleNamespace(args=("hello", {"max_gen_toks": 2}))])
    assert isinstance(prediction, str)
    (folder / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        NativeLM(folder, "cpu", dict(block_size=33792))
    with pytest.raises(ValueError, match="asset changed"):
        budget.verify_ulysses_checkpoint(folder, v2=True)


@pytest.mark.parametrize("name,output,indices,windows,counts", [
    ("lla_8b_v2_3", "out/v2-p3", (0, 3, 5), (33792, 263168, 1049600), [19, 18, 17]),
    ("lla_8b_v2_4", "out/v2-p3-4", (0, 2, 3, 5), (33792, 132096, 263168, 1049600), [19, 19, 18, 17]),
    ("lla_8b_v2_64k_512k", "out/v2-p3-64k-512k", (1, 4), (66560, 525312), [19, 17]),
])
def test_v2_lengths_have_the_same_tasks_as_v1(tmp_path, name, output, indices, windows, counts):
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
               LLA_V2_ROOT=str(tmp_path), LLA_CHECKPOINT_DIR="/old", LLA_OUTPUT_DIR="out",
               LLA_NIAH_DATA_TOKENIZER_DIR="/wrong", EVAL_LENGTHS="512k", EVAL_SUITES="ppl",
               LIMIT="1", EVAL_MAIN="1", NIAH_ONLY="1", LLA_ULYSSES="main")

    def preview(*args):
        log = subprocess.check_output(["bash", "majob.sh", *args, "--print-config"],
                                      cwd=ROOT, env=env, text=True)
        assert "main limit: all; long limit: 100" in log and "\nMain:" not in log
        return log, [line.split("|")[1:] for line in log.splitlines() if "|" in line]

    log, stages = preview(f"configs/{name}.yaml")
    _, reference = preview("eval", "--ulysses", "long")
    assert f"Checkpoint: {tmp_path}/cpt" in log and f"NIAH data tokenizer: {tmp_path}/cpt" in log
    assert f"Results: {output}" in log.splitlines()
    assert stages == [reference[i] for i in indices]
    assert [len(main.split(",")) + len(ruler.split(",")) for _, _, main, ruler, _ in stages] == counts
    budgets = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
    assert len(budgets) == len(windows)
    assert budget.P3_BYTES[66560] == 3_984_425_856
    assert budget.P3_BYTES[132096] == 4_731_709_824
    assert budget.P3_BYTES[525312] == 6_222_144_384
    for window, plan in zip(windows, budgets):
        cache = MixerCache(replace(budget.QWEN8B, block_size=window, v2=True), 1, "meta", torch.bfloat16)
        measured = 36 * sum(buf.nbytes for buf in cache.buffers())
        assert plan == budget.ulysses_budget(window, measured, v2=True)
        assert plan["persistent_cache_bytes"] == measured < plan["target_cache_bytes"] == budget.P3_BYTES[window]
