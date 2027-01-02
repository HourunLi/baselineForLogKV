import json
import os
from pathlib import Path
import py_compile
import shutil
import socket
import subprocess
import sys

import pytest


@pytest.mark.parametrize("mode", ["long", "main", "v2", "four", "64k_512k"])
def test_ulysses_preview(tmp_path, mode):
    repo = Path(__file__).resolve().parents[1]
    presets = {"v2": "3", "four": "4", "64k_512k": "64k_512k"}
    config = f"configs/infini_{presets.get(mode, 'eval')}.yaml"
    for name in ("majob.sh", "eval.sh", config):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(repo / name, tmp_path / name)
    (tmp_path / "scripts").mkdir()
    shutil.copy(repo / "scripts/node_pycache.sh", tmp_path / "scripts")
    (tmp_path / "scripts/hattention_env.sh").write_text('PYTHON_BIN="$TEST_PYTHON"\n')
    pythonpath = os.pathsep.join(filter(None, (str(repo), os.getenv("PYTHONPATH"))))
    env = dict(os.environ, PYTHONPATH=pythonpath, TEST_PYTHON=sys.executable, EVAL_MAIN="1",
               EVAL_LENGTHS="512k", EVAL_SUITES="books", LIMIT="1", NIAH_ONLY="1",
               YARN_MODE="fixed", LONG_PPL_DOCS="1", INFINI_OUTPUT_DIR=str(tmp_path))
    args = [config] if mode in presets else ["eval", "--ulysses", mode]
    lines = subprocess.check_output(["bash", "majob.sh", *args, "--print-config"],
                                    cwd=tmp_path, env=env, text=True).splitlines()
    budgets = [json.loads(row) for row in lines if row.startswith('{"budget_source"')]
    assert "Main limit: all | long limit: 100 | PPL documents: 100" in lines
    passes = [row.split("|") for row in lines if row.startswith("  ") and "|{" in row]
    if mode != "main":
        counts = [len(row[3].split(",")) + len(row[4].split(",")) for row in passes]
        assert len(passes) == len(budgets)
        assert not any(row.startswith("Main: ") for row in lines)
        if mode == "long":
            assert len(passes) == 6 and sum(counts) == 109
        else:
            p3 = "ulysses-p3-k24-p2048-pre-rope"
            output = p3 + {"v2": "", "four": "-4", "64k_512k": "-64k-512k"}[mode]
            assert f"Results: {tmp_path / output}" in lines
            assert ("Long-context passes (YARN_MODE=per_length, EVAL_SUITES=ruler,babilong,ppl,books,turns,"
                    "longbench2,infinitebench, main line first: 0):") in lines
            expected = [(32768, 3233008512, 19), (262144, 5474874240, 18), (1048576, 6222144384, 17)]
            if mode == "four":
                expected.insert(1, (131072, 4731709824, 19))
            elif mode == "64k_512k":
                expected = [(65536, 3984425856, 19), (524288, 6222144384, 17)]
                assert [json.loads(row[1])["rope_adjustments"]["factor"] for row in passes] == [2, 16]
                assert [len(row[4].split(",")) for row in passes] == [13, 12]
            assert [json.loads(row[2]) for row in passes] == [[length] for length, _, _ in expected]
            assert [b["dense_reference_window_tokens"] for b in budgets] == [length + 1024 for length, _, _ in expected]
            assert [b["reference_logkv_bytes"] for b in budgets] == [size for _, size, _ in expected]
            assert counts == [count for _, _, count in expected]
            assert all(b["budget_source"] == p3 and b["memory_position_encoding"] == "pre_rope" for b in budgets)
            assert all(b["segment_length"] == 2048 and b["persistent_cache_bytes"] == 321011712 for b in budgets)
        for row, budget in zip(passes, budgets):
            assert json.loads(row[1])["block_size"] == budget["dense_reference_window_tokens"]
            assert row[5] == ""
    else:
        assert not passes and len(budgets) == 1
        assert budgets[0]["dense_reference_window_tokens"] == 32768
        assert len(next(row for row in lines if row.startswith("Main: ")).split(",")) == 49
        niah = next(row for row in lines if row.startswith("NIAH: "))
        assert len(niah.split(" at ")[0].split(",")) == 20
        assert json.loads(niah.split(" at ")[1]) == [1024, 2048, 4096, 8192, 16384, 32768]


@pytest.mark.parametrize("mode,fail", [("--pipeline", ""), ("--check", ""), ("--pipeline", "cpt:1"),
                                       ("configs/infini_cpt_v2.yaml", "")])
def test_modelarts_entrypoint(tmp_path, mode, fail):
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "scripts").mkdir()
    shutil.copy(repo / "scripts/node_pycache.sh", tmp_path / "scripts")
    (tmp_path / "configs").mkdir()
    shutil.copy(repo / "configs/infini_cpt.yaml", tmp_path / "configs")
    shutil.copy(repo / "configs/infini_cpt_v2.yaml", tmp_path / "configs")
    shutil.copy(repo / "majob.sh", tmp_path)
    (tmp_path / "scripts/hattention_env.sh").write_text('PYTHON_BIN="$TEST_PYTHON"\n')
    (tmp_path / "scripts/train_infini.sh").write_text(
        'echo "$PYTHONPYCACHEPREFIX" >> "cache.$NODE_RANK"\n'
        'echo "$1" >> "stages.$NODE_RANK"\n[[ "$1:$NODE_RANK" != "$FAIL_STAGE" ]]\n')
    (tmp_path / "eval.sh").write_text(
        '[[ "$INFINI_CHECKPOINT_DIR" == "$INFINI_OUTPUT_ROOT/cpt" ]] || exit 1\n'
        'echo "$PYTHONPYCACHEPREFIX" >> "cache.$NODE_RANK"\n'
        'echo "${1:-eval}" >> "stages.$NODE_RANK"\n')
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1] - 2
    env = dict(os.environ, PYTHONPATH=str(repo), TEST_PYTHON=sys.executable, MA_NUM_HOSTS="2",
               MA_NUM_GPUS="8", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
               INFINI_OUTPUT_ROOT=str(tmp_path / "output"), FAIL_STAGE=fail)
    env.pop("MA_VJ_NAME", None)
    workers = [subprocess.Popen(["bash", "majob.sh", mode], cwd=tmp_path,
                                env=dict(env, VC_TASK_INDEX=str(i))) for i in range(2)]
    try:
        for worker in workers:
            assert (worker.wait(timeout=90) != 0) == bool(fail)
    finally:
        for worker in workers:
            worker.kill()
            worker.wait()
    caches = set()
    for rank in range(2):
        v2 = mode.endswith(".yaml")
        expected = ["check"] if v2 else ["check", "--check-runtime"]
        if rank == 0 and not v2:
            expected.append("--check-data")
        if mode == "--pipeline" or v2:
            if rank == 0:
                expected.append("prepare")
            expected.append("cpt")
            if not fail and not v2:
                expected.append("eval")
        assert (tmp_path / f"stages.{rank}").read_text().splitlines() == expected
        paths = (tmp_path / f"cache.{rank}").read_text().splitlines()
        assert len(paths) == len(expected) and len(set(paths)) == 1
        assert paths[0].startswith("/tmp/infini-pyc.") and not Path(paths[0]).exists()
        caches.add(paths[0])
    assert len(caches) == 2


def test_train_ignores_damaged_shared_bytecode(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    for name in ("majob.sh", "scripts/train_infini.sh", "scripts/nccl_env.sh", "scripts/node_pycache.sh"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(repo / name, tmp_path / name)
    package = tmp_path / "infini_attention"
    package.mkdir()
    (package / "__init__.py").touch()
    module = package / "train.py"
    module.write_text(
        "import sys, pathlib\n"
        "assert pathlib.Path(__cached__).is_file()\n"
        "assert __cached__.startswith(sys.pycache_prefix + '/')\n"
        "print(sys.pycache_prefix)\n")
    cache = package / "__pycache__" / f"train.{sys.implementation.cache_tag}.pyc"
    py_compile.compile(str(module), cfile=str(cache), doraise=True)
    broken = cache.read_bytes()[:16] + b"?"
    cache.write_bytes(broken)
    env = dict(os.environ, INFINI_TRAIN_PYTHON=sys.executable, TMPDIR=str(tmp_path))
    for key in ("PYTHONPYCACHEPREFIX", "PYTHONDONTWRITEBYTECODE", "INFINI_NODE_PYCACHE"):
        env.pop(key, None)
    raw = subprocess.run([sys.executable, "-m", "infini_attention.train"], cwd=tmp_path,
                         env=env, capture_output=True, text=True)
    assert raw.returncode and "bad marshal data" in raw.stderr
    prefix = subprocess.check_output(["bash", "majob.sh", "--train", "cpt", "--print-config"],
                                     cwd=tmp_path, env=env, text=True).strip()
    assert prefix.startswith("/tmp/infini-pyc.") and not Path(prefix).exists()
    assert cache.read_bytes() == broken
