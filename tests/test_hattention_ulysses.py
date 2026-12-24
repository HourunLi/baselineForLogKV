import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from lla_bench import budget
from lla_bench.model import HAttentionLM, HConfig, MixerCache
from lla_bench.student import export_checkpoint


@pytest.mark.parametrize("window,limit,target,actual", [
    (32768, 3244618368, 1.49, 3.99),
    (33792, 3244618368, 1.54, 4.12),
    (66560, 3991888512, 2.46, 7.64),
    (132096, 4739158656, 4.11, 14.31),
    (263168, 5486428800, 7.07, 27.02),
    (525312, 6233698944, 12.43, 51.24),
    (1049600, 6233698944, 24.83, 97.51),
])
def test_ulysses_bytes(window, limit, target, actual):
    cache = MixerCache(replace(budget.QWEN8B, block_size=window), 1, "meta", torch.bfloat16)
    measured = 36 * sum(buf.nbytes for buf in cache.buffers())
    plan = budget.ulysses_budget(window, measured)
    assert plan["persistent_cache_bytes"] == measured < plan["reference_logkv_bytes"] == limit
    assert plan["unused_reference_bytes"] == limit - measured
    assert round(plan["reference_kv_byte_compression_factor"], 2) == target
    assert round(plan["kv_byte_compression_factor"], 2) == actual


def test_mismatched_storage_or_budget_fails(monkeypatch):
    with pytest.raises(ValueError, match="allocation mismatch"):
        budget.ulysses_budget(32768, 1)
    monkeypatch.setitem(budget.ULYSSES_BYTES, 32768, 1)
    with pytest.raises(ValueError, match="above the Ulysses limit"):
        budget.ulysses_budget(32768)


def test_ulysses_requires_intact_cpt(tmp_path, monkeypatch):
    cfg = HConfig(16, 2, 1, 64, 1, 8, 8, 1, 4, 1e-6, False, True,
                  trained_levels=16, student=True, mlp_width=32)
    folder = tmp_path / "student"
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / filename).write_text("{}")
    export_checkpoint(folder, cfg, HAttentionLM(cfg).state_dict(), tmp_path, dict(stage="cpt", actual_steps=1))
    with pytest.raises(ValueError, match="Qwen3-8B"):
        budget.verify_ulysses_checkpoint(folder)
    monkeypatch.setattr(budget, "QWEN8B", cfg)
    budget.verify_ulysses_checkpoint(folder)
    manifest = folder / "training.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "stage": "distill"}))
    with pytest.raises(ValueError, match="CPT"):
        budget.verify_ulysses_checkpoint(folder)
    (folder / "tokenizer.json").write_text("changed")
    with pytest.raises(ValueError, match="asset changed"):
        budget.verify_ulysses_checkpoint(folder)


def test_ulysses_launch_previews(tmp_path):
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}", LLA_STUDENT_ROOT=str(tmp_path),
               EVAL_LENGTHS="512K", LIMIT="1", NIAH_ONLY="1", EVAL_SUITES="ppl")
    env.pop("LLA_CHECKPOINT_DIR", None)

    def preview(*args):
        result = subprocess.check_output(["bash", "majob.sh", *args, "--print-config"],
                                         cwd=Path(__file__).resolve().parents[1], env=env, text=True)
        assert f"Checkpoint: {tmp_path}/cpt" in result
        assert "main limit: all; long limit: 100" in result
        return result.splitlines()

    lines = preview("eval", "--ulysses", "long")
    assert not any(line.startswith("Main: ") for line in lines)
    passes = [line.split("|") for line in lines if "|" in line]
    assert len(passes) == 6
    for i, (_, cfg, lengths, tasks, ruler, optional) in enumerate(passes):
        length = 32768 << i
        assert json.loads(cfg) == {"block_size": length + 1024}
        assert json.loads(lengths) == [length] and not optional
        assert len(tasks.split(",")) == (6 if i < 4 else 5)
        assert len(ruler.split(",")) == (13 if i < 3 else 12)
        assert "long_ppl_books_" in tasks and "babilong_" in tasks and "niah_turns_" in tasks
    subset = preview("configs/lla_3.yaml")
    assert not any(line.startswith("Main: ") for line in subset)
    assert [line.split("|") for line in subset if "|" in line] == [passes[i] for i in (0, 3, 5)]
    budgets = [json.loads(line) for line in subset if line.startswith("{")]
    assert budgets == [budget.ulysses_budget(window) for window in (33792, 263168, 1049600)]

    lines = preview("eval", "--ulysses", "main")
    assert not any("|" in line for line in lines)
    assert len(next(line for line in lines if line.startswith("Main: ")).split(",")) == 49
    niah, lengths = next(line for line in lines if line.startswith("NIAH: ")).split(" at ")
    assert len(niah.split(",")) == 20
    assert json.loads(lengths) == [1024, 2048, 4096, 8192, 16384, 32768]
