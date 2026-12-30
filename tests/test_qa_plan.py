"""Check the ModelArts entry point and the frozen long-context protocol without loading weights."""
import json
import os
from pathlib import Path
import subprocess
import sys

from kvbench import method, run

ROOT = Path(__file__).resolve().parents[1]
CONFIG = f"configs/{method.NAME.lower()}_8b.yaml"


def _plan(*args):
    env = dict(os.environ, BASELINE_PYTHON=sys.executable)
    for name in ("LIMIT", "LONG_EVAL_LIMIT"):
        env.pop(name, None)
    return json.loads(subprocess.check_output(["bash", "majob.sh", CONFIG, *args, "--print-config"], cwd=ROOT, env=env))


def test_modelarts_long_plan():
    plan = _plan()
    assert plan["backend"] == method.NAME
    assert plan["reference_config"]["protocol"] == "query_agnostic"
    assert plan["reference_config"]["eval_main"] is False
    assert Path(plan["output"]) == ROOT / "outputs" / method.NAME / "query_agnostic/base"
    assert all((ROOT / path).is_file() for path in method.SOURCE_FILES)
    stages = plan["stages"]
    assert len(stages) == 12
    targets = (3233008512, 3984425856, 4731709824, 5474874240, 6222144384, 6222144384)
    for i, name in enumerate(("32k", "64k", "128k", "256k", "512k", "1m")):
        main, niah = stages[2*i:2*i+2]
        length = 32768 << i
        suites = ["babilong", "long_ppl", "long_ppl_books", "niah_turns", "longbench2"]
        if length <= 262144:
            suites.append("infinitebench")
        assert main["benchmark"].split(",") == [f"{s}_{name}" for s in suites]
        assert niah["benchmark"].split(",") == run.reference.ruler_tasks(length)
        assert len(niah["benchmark"].split(",")) == (13 if length <= 131072 else 12)
        for group, row, reserve in (("main", main, 4352), ("niah", niah, 1024)):
            assert row["folder"] == f"long{name}/{group}"
            assert row["lengths"] == [length] and row["limit"] == 100
            assert row["config_overrides"]["block_size"] == length + 1024
            rope = row["config_overrides"]["rope_adjustments"]
            assert rope == (dict(factor=2**i, beta_fast=32, beta_slow=1, original_max_seq_len=32768) if i else None)
            assert row["suffix_reserve"] == reserve and row["turn_reserve"] == 1024
            assert row["kv_budget_bytes"] == targets[i]
            assert "p3_256k_bprime" not in row
            assert row["dense_cache_bytes"] == (length + 1024) * 36 * 8 * 128 * 4
            assert row["target_compression_factor"] == row["dense_cache_bytes"] / targets[i]
            assert row["projected_cache_bytes"] == row["cache_plan"]["allocated_bytes"] <= targets[i]
            caps = row["cache_plan"]["document_capacities"]
            assert len(caps) == 36 and min(caps) > 0
            assert (sum(caps) + 36 * reserve) * 8 * 128 * 4 <= row["projected_cache_bytes"]


def test_p3_256k_budgets():
    targets = {40: 1648073088, 90: 2367266688, 170: 3517976448, 357: 5474874240, 680: 8061828480}
    for bprime, target in targets.items():
        plan = _plan("--p3-256k-bprime", str(bprime))
        row, = plan["stages"]
        assert plan["weight_role"] == "base"
        assert Path(plan["output"]) == ROOT / "outputs" / method.NAME / "query_agnostic/base" / f"p3_256k_b{bprime}"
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
        assert row["projected_cache_bytes"] == row["cache_plan"]["allocated_bytes"]
        assert 0 <= target - row["projected_cache_bytes"] < 36 * 8 * 512


def test_p3_256k_stage_restart(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["kvbench.run", str(ROOT / CONFIG), "--p3-256k-bprime", "90",
                                     "--limit", "1", "--output", str(tmp_path)])
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    run.main()
    cmd, = calls
    assert "torch.distributed.run" in cmd and cmd[-2:] == ["--stage", "0"]
    monkeypatch.setattr(sys, "argv", cmd[cmd.index("kvbench.run"):])
    stages = []
    monkeypatch.setattr(run, "run_stage", lambda *args: stages.append(args))
    run.main()
    (_, row, _, _, _, output), = stages
    assert row["limit"] == 1 and row["kv_budget_bytes"] == 2367266688
    assert output == tmp_path.resolve() / "p3_256k_b90"


def test_distributed_stage_launch(monkeypatch):
    for key, value in dict(MA_NUM_HOSTS="2", MA_NUM_GPUS="8", VC_TASK_INDEX="1",
                           MASTER_ADDR="master", EVAL_MASTER_PORT="6001").items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "argv", ["kvbench.run", str(ROOT / CONFIG), "--lengths", "512k,1m",
                                      "--suites", "ruler", "--limit", "1"])
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, *, env, check: calls.append((cmd, check)))
    run.main()
    assert len(calls) == 2
    for i, (cmd, checked) in enumerate(calls):
        assert checked and cmd[-2:] == ["--stage", str(i)]
        assert cmd[cmd.index("--master_port") + 1] == str(6001 + i)
        assert cmd[cmd.index("--nproc_per_node") + 1] == "8"
