"""Check the ModelArts entry point and the frozen long-context protocol without loading weights."""
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys

from kvbench import method, run

ROOT = Path(__file__).resolve().parents[1]
CONFIG = f"configs/{method.NAME.lower()}_8b.yaml"


def test_launcher_ignores_corrupt_bytecode(tmp_path, monkeypatch):
    shutil.copy(ROOT / "majob.sh", tmp_path)
    package = tmp_path / "kvbench"
    shutil.copytree(ROOT / "kvbench", package, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(sys, "pycache_prefix", None)
    cache = Path(py_compile.compile(str(package / "method.py"), doraise=True))
    broken = cache.read_bytes()[:16] + b"?"  # Valid CPython header, invalid marshal payload.
    cache.write_bytes(broken)
    env = dict(os.environ, BASELINE_PYTHON=sys.executable)
    env.pop("PYTHONPYCACHEPREFIX", None)
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    plan = subprocess.check_output(["bash", "majob.sh", ROOT / CONFIG, "--lengths", "128k", "--print-config"],
                                   cwd=tmp_path, env=env)
    assert [s["folder"] for s in json.loads(plan)["stages"]] == ["long128k/main", "long128k/niah"]
    assert cache.read_bytes() == broken
    assert list(package.rglob("*.pyc")) == [cache]


def test_modelarts_long_plan():
    env = dict(os.environ, BASELINE_PYTHON=sys.executable)
    for name in ("LIMIT", "LONG_EVAL_LIMIT"):
        env.pop(name, None)
    plan = json.loads(subprocess.check_output(["bash", "majob.sh", CONFIG, "--print-config"], cwd=ROOT, env=env))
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
            assert row["dense_cache_bytes"] == (length + 1024) * 36 * 8 * 128 * 4
            assert row["target_compression_factor"] == row["dense_cache_bytes"] / targets[i]
            assert row["projected_cache_bytes"] == row["cache_plan"]["allocated_bytes"] <= targets[i]
            caps = row["cache_plan"]["document_capacities"]
            assert len(caps) == 36 and min(caps) > 0
            assert (sum(caps) + 36 * reserve) * 8 * 128 * 4 <= row["projected_cache_bytes"]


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
