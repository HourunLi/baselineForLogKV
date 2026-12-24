"""Offline environment and provenance for the reference evaluator."""
import hashlib
import json
import importlib.metadata
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_HF_CACHE_BASE = "/home/ma-user/work/bucket-pangu-green/lihourun/data/hf_cache"

def configure_hf_environment(base: str = DEFAULT_HF_CACHE_BASE, offline: bool = True) -> dict:
    values = dict(
        HF_HOME=base, HF_DATASETS_CACHE=f"{base}/hf_cache", HF_EVALUATE_CACHE=f"{base}/evaluate",
        HF_MODULES_CACHE=f"{base}/modules", HUGGINGFACE_HUB_CACHE=f"{base}/hub", HF_HUB_CACHE=f"{base}/hub",
        RULER_CACHE_DIR=f"{base}/ruler_cache", NLTK_DATA=f"{base}/nltk_data",
        HF_HUB_OFFLINE="1" if offline else "0", HF_DATASETS_OFFLINE="1" if offline else "0",
        HF_DATASETS_IN_MEMORY_MAX_SIZE="0", HF_DATASETS_TRUST_REMOTE_CODE="1",
        TOKENIZERS_PARALLELISM="false", HF_ALLOW_CODE_EVAL="1",
    )
    os.environ.update(values)
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    return values


EVAL_REQUIREMENTS = (("lm-eval", (0, 4, 9), "This evaluator"), ("datasets", (4, 7), "The shared offline cache"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_sha256(path: Path) -> str:
    """Share one identity across this launch's isolated torchrun stages on rank zero."""
    scratch = os.environ.get("BASELINE_PPL_SCRATCH")
    if not scratch:
        return file_sha256(path)
    marker = Path(scratch) / "checkpoint.json"
    stat = path.stat()
    identity = [str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["file"] != identity:
            raise RuntimeError("Checkpoint changed between evaluation stages. Pin a single export with --model.")
        return saved["digest"]
    digest = file_sha256(path)
    after = path.stat()
    if (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise RuntimeError("Checkpoint changed during hashing")
    marker.write_text(json.dumps(dict(file=identity, digest=digest)))
    return digest


def _versions() -> dict:
    out = {}
    for name in ("torch", "lm-eval", "datasets", "pyarrow", "transformers", "tokenizers", "numpy"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def check_evaluation_environment() -> None:
    """Fail before importing the harness when the installed packages cannot run it or read the shared cache."""
    versions = _versions()
    for name, minimum, needed_by in EVAL_REQUIREMENTS:
        found = versions[name]
        if found is None or tuple(int(part) for part in re.findall(r"\d+", found)[:len(minimum)]) < minimum:
            raise RuntimeError(f"{needed_by} needs {name}>={'.'.join(map(str, minimum))}, found "
                               f"{found or 'none'}; evaluate in SemanticLogKV's environment (torch218) "
                               "without changing its packages")


def runtime_environment() -> dict:
    """Interpreter, CUDA runtime and driver; environment names do not prove versions."""
    import torch

    driver = None
    if torch.cuda.is_available():
        try:
            driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=30, check=True).stdout.split()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            driver = None
    return {"python": sys.version.split()[0], "python_executable": sys.executable, "platform": platform.platform(),
            "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "nvidia_driver": driver}
