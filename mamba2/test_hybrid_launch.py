"""Check that both NVIDIA launchers evaluate the same tasks on separate assets."""
import os
from pathlib import Path
import subprocess
import sys

from fetch_nvidia import HYBRID_REPO


def test_hybrid_launch(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("NVIDIA_MAMBA_DIR", str(tmp_path / "pure"))
    monkeypatch.setenv("NVIDIA_MAMBA_RESULTS", str(tmp_path / "pure-results"))
    monkeypatch.setenv("NVIDIA_MAMBA_HYBRID_DIR", str(tmp_path / "hybrid"))
    monkeypatch.setenv("NVIDIA_MAMBA_HYBRID_RESULTS", str(tmp_path / "hybrid-results"))
    monkeypatch.setenv("EVAL_MAIN", "1")
    monkeypatch.setenv("EVAL_LENGTHS", "64k")
    monkeypatch.setenv("LIMIT", "1")

    def preview(name):
        return subprocess.check_output(["bash", "majob.sh", f"exp/{name}.yaml", "--print-config"],
                                       cwd=root, text=True)

    hybrid = preview("nvidia_hybrid_128k")
    assert f"Checkpoint: {tmp_path}/hybrid\n" in hybrid
    assert f"Architecture: {HYBRID_REPO}. Main line: 0. Per-task limit: 100" in hybrid
    rows = [line.strip() for line in hybrid.splitlines() if "|" in line]
    assert [row.split("|")[0] for row in rows] == [
        f"{tmp_path}/hybrid-results/long{length}" for length in ("32k", "128k", "256k", "1m")]
    assert rows == [line.strip().replace("/pure-results/", "/hybrid-results/")
                    for line in preview("nvidia_3").splitlines() if "|" in line]
