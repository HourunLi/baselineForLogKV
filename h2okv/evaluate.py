"""Evaluate this KV-compression baseline under SemanticLogKV's evaluation contract.

Same tasks (the project-owned ``configs/eval_suites.yaml`` lists the reference's
47 main entries and 3 NIAH entries at 32K, defined by the installed lm-eval), same
offline HF/RULER caches, same prompt/scoring/generation rules, same KV-entry and
speed metrics and the same result-file layout, so results line up with
SemanticLogKV runs in the same environment. ``--context 64k–1m`` switches to
SemanticLogKV's long-context stages instead: window, YaRN and RULER length from
``configs/eval_suites.yaml``, the ``long`` suite (BABILong and long-document
perplexity, task files under ``tasks/``) and the ``ruler`` suite (all 13 RULER
tasks), 100 samples per task. Run from the project root in
SemanticLogKV's evaluation environment (torch218), without installing anything
there. Single GPU or one model per GPU with torchrun; ``majob.sh`` runs both suites:

    python -m torch.distributed.run --standalone --nproc_per_node 1 -m h2okv.evaluate \\
        --config configs/qwen3_1.7b_32k_h2o.yaml --suite niah --limit 4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import socket
import subprocess
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import yaml

# Only torch-free modules at import time, so --print-config runs without torch or lm-eval.
from . import method
from .logkv_budget import ULYSSES, WIDTHS, budget_label, logkv_budget_bytes
from .data_env import DEFAULT_HF_CACHE_BASE, configure_hf_environment
from .options import LOGLIKELIHOOD_MODES
from .qwen3_config import detect_weights_format, load_config

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DEFAULT_BASE = "/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-1.7B-Base/"
DEFAULT_EVAL_SUITES = REPO_ROOT / "configs" / "eval_suites.yaml"
# Project copies of SemanticLogKV's long-context task files (BABILong by length, long-document perplexity).
LONG_TASKS_DIR = REPO_ROOT / "tasks"
SUITES = ("main", "longbench", "niah", "long", "ruler")
CONTEXTS = ("32k", "64k", "128k", "256k", "512k", "1m")
SHORT_SUITES, LONG_SUITES = ("main", "longbench", "niah"), ("long", "ruler")
ELEMENT_SIZE = {"bfloat16": 2, "float16": 2, "float32": 4}
# Requirements of this code and the shared offline cache, not a target environment: evaluation adapts to
# SemanticLogKV's environment (torch218: lm-eval 0.4.11, datasets 4.8.4 on 2026-10-16). lm-eval 0.4.9 is the
# oldest release whose LM interface and simple_evaluate this evaluator was checked against; the cache's IFEval
# entry uses the Json feature type, which datasets reads from 4.7 on. Each result records the exact versions
# and compare_results refuses files whose versions differ.
EVAL_REQUIREMENTS = (("lm-eval", (0, 4, 9), "This evaluator"), ("datasets", (4, 7), "The shared offline cache"))
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "vocab.json", "merges.txt", "generation_config.json")


def _limit(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("--limit must be positive")
    return int(number) if number >= 1 and number.is_integer() else number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="YAML of option names (dashes or underscores); CLI wins")
    group = parser.add_argument_group("model, tasks and evaluation contract")
    group.add_argument("--model", default=DEFAULT_BASE,
                       help="Base checkpoint dir: SemanticLogKV ckpt_dir with lit_model.pth, or a HF Qwen3 dir")
    group.add_argument("--tokenizer-dir", default=None, help="Defaults to --model")
    group.add_argument("--weights-format", choices=("auto", "litgpt", "hf"), default="auto")
    group.add_argument("--suite", choices=SUITES, default=None,
                       help="Reference task group from --eval-suites; outputs go to <output>/<suite> "
                            "(main/longbench/niah at 32k; long/ruler at longer contexts)")
    group.add_argument("--context", choices=CONTEXTS, default="32k",
                       help="32k: the formal 32K protocol; other contexts: SemanticLogKV's long-context window, YaRN "
                            "and RULER length from --eval-suites")
    group.add_argument("--prefill-chunk-size", type=int, default=None,
                       help="Feed cached forwards through the model this many tokens at a time (streaming)")
    group.add_argument("--long-ppl-data", default=None,
                       help="LONG_PPL_DATA for the long_ppl tasks (parquet/jsonl file or folder; env wins if set)")
    group.add_argument("--babilong-dataset", default=None,
                       help="BABILONG_DATASET: a local copy of RMT-team/babilong-1k-samples (env wins if set)")
    group.add_argument("--tasks", default=None, help="Comma-separated lm-eval tasks (diagnostics; not with --suite)")
    group.add_argument("--eval-suites", type=Path, default=DEFAULT_EVAL_SUITES,
                       help="Project-owned main/NIAH task lists and NIAH lengths")
    group.add_argument("--include-path", default=None, help="Extra directory of lm-eval task YAMLs")
    group.add_argument("--limit", type=_limit, default=None, help="First N docs per task (same for every method)")
    group.add_argument("--max-seq-length", type=int, default=32768, help="Model window shared with SemanticLogKV")
    group.add_argument("--ruler-lengths", default=None,
                       help="metadata.max_seq_lengths for --tasks runs (default: --max-seq-length)")
    group.add_argument("--ruler-pretrained", default=None,
                       help="metadata.pretrained string for RULER (default: tokenizer dir exactly as given)")
    group.add_argument("--hf-cache-base", default=DEFAULT_HF_CACHE_BASE,
                       help="Prepared offline HF/RULER cache root; evaluation never downloads data")
    group.add_argument("--output", default=None, help="Result directory (default: outputs/<method>-<budget>)")
    group.add_argument("--device", default=None, help="Default: cuda:LOCAL_RANK, or cpu without CUDA")
    group.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    group.add_argument("--loglikelihood-mode", choices=LOGLIKELIHOOD_MODES, default="compress_context",
                       help="compress_context: score the continuation against the compressed context; "
                            "single_forward: one prefill (scores then equal FullKV)")
    group.add_argument("--no-weight-hash", action="store_true", help="Skip hashing weights for provenance")
    group.add_argument("--print-config", action="store_true", help="Resolve settings without loading weights")
    method.add_method_args(parser)
    return parser


def load_context(path: Path, context: str) -> dict | None:
    """Window, YaRN, RULER length, long tasks and sample limit of a long context (None for 32k)."""
    if context == "32k":
        return None
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    try:
        entry = dict(config["contexts"][context])
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} defines no long context {context!r}") from error
    entry["ruler_tasks"] = list(config.get("ruler_tasks") or [])
    if entry["ruler_length"] > 131072:
        entry["ruler_tasks"] = [task for task in entry["ruler_tasks"] if task != "ruler_qa_squad"]
    entry["limit"] = config.get("long_limit")
    return entry


def load_eval_suite(path: Path, suite: str, context: str = "32k") -> tuple[list[str], list[int] | None]:
    """Task names (and NIAH/RULER lengths) of one reference stage from the project-owned list."""
    if suite in LONG_SUITES:
        entry = load_context(path, context)
        tasks = entry["ruler_tasks"] if suite == "ruler" else list(entry["long_tasks"])
        if not tasks or any(not isinstance(task, str) or not task.strip() for task in tasks):
            raise ValueError(f"Evaluation suite {suite!r} has no valid tasks for {context} in {path}")
        return tasks, [int(entry["ruler_length"])]
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    tasks = list(config.get("niah_tasks" if suite == "niah" else "main_tasks") or [])
    if suite == "longbench":
        tasks = [task for task in tasks if task.startswith("longbench_")]
    if not tasks or any(not isinstance(task, str) or not task.strip() for task in tasks):
        raise ValueError(f"Evaluation suite {suite!r} has no valid tasks in {path}")
    lengths = [int(item) for item in config["niah_max_seq_lengths"]] if suite == "niah" else None
    return tasks, lengths


def uses_ruler_metadata(tasks: list[str]) -> bool:
    # long_ppl builds its samples with the tokenizer named in the same metadata.
    return any(task.startswith(("niah_", "ruler_", "long_ppl")) for task in tasks)


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    known, _ = parser.parse_known_args(argv)
    if known.config is not None:
        config = yaml.safe_load(Path(known.config).read_text(encoding="utf-8")) or {}
        config = {str(key).replace("-", "_"): value for key, value in config.items()}
        unknown = sorted(set(config) - {action.dest for action in parser._actions} - {"config"})
        if unknown:
            parser.error(f"Unknown keys in {known.config}: {', '.join(unknown)}")
        parser.set_defaults(**config)
    args = parser.parse_args(argv)
    if isinstance(args.limit, str):
        args.limit = _limit(args.limit)
    args.tokenizer_dir = args.tokenizer_dir or args.model
    args.ruler_pretrained = args.ruler_pretrained or str(args.tokenizer_dir)
    if (args.suite is None) == (args.tasks is None):
        parser.error("Choose exactly one of --suite (reference task group) and --tasks (diagnostics)")
    args.long_context = load_context(args.eval_suites, args.context)
    args.rope_scaling = None
    if args.long_context is not None:
        window = int(args.long_context["max_seq_length"])
        if args.max_seq_length not in (32768, window):
            parser.error(f"--context {args.context} fixes the window at {window}; drop --max-seq-length")
        args.max_seq_length, args.rope_scaling = window, dict(args.long_context["rope_scaling"])
        if args.limit is None and args.suite in LONG_SUITES:
            args.limit = args.long_context["limit"]
        if args.include_path is None:
            args.include_path = str(LONG_TASKS_DIR)
    suite_lengths = None
    if args.suite is not None:
        if args.ruler_lengths is not None:
            parser.error("--suite fixes the NIAH lengths; --ruler-lengths applies to --tasks runs only")
        if (args.suite in LONG_SUITES) != (args.long_context is not None):
            parser.error(f"--suite {args.suite} runs at {'64k/128k/256k/512k/1m' if args.suite in LONG_SUITES else '32k'}, "
                         f"not --context {args.context}")
        tasks, suite_lengths = load_eval_suite(args.eval_suites, args.suite, args.context)
        args.tasks = ",".join(tasks)
    task_list = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if not task_list:
        parser.error("--tasks selected no task")
    args.tasks = ",".join(task_list)
    lengths = suite_lengths if suite_lengths is not None else args.ruler_lengths
    if lengths is None:
        lengths = [args.max_seq_length]
    elif isinstance(lengths, str):
        lengths = [int(item) for item in lengths.split(",") if item.strip()]
    args.ruler_lengths = [int(item) for item in lengths]
    if not args.ruler_lengths or min(args.ruler_lengths) <= 0 or max(args.ruler_lengths) > args.max_seq_length:
        parser.error("NIAH/RULER lengths must be positive and within --max-seq-length")
    # Like the reference scripts, only NIAH/RULER tasks receive generation metadata.
    args.metadata = ({"pretrained": args.ruler_pretrained, "max_seq_lengths": args.ruler_lengths}
                     if uses_ruler_metadata(task_list) else None)
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")
    if getattr(args, "streaming", False) and args.method != "fullkv" and not args.prefill_chunk_size:
        parser.error("--streaming needs --prefill-chunk-size (the prompt is evicted chunk by chunk)")
    if args.logkv_budget is not None and args.logkv_budget != ULYSSES:
        parser.error(f"Unknown logkv_budget: {args.logkv_budget}")
    matched = args.logkv_budget is not None or args.logkv_budget_k is not None or args.logkv_budget_result is not None
    if matched and (args.method != "h2o" or not args.streaming or args.budget_bytes is not None
                    or args.budget_from_result is not None):
        parser.error("LogKV byte matching requires streaming H2O and a single budget source")
    if args.method != "fullkv" and (args.budget_bytes is not None or matched):
        model_dir = Path(args.model).expanduser()
        try:
            weights_format = detect_weights_format(model_dir) if args.weights_format == "auto" else args.weights_format
            model_config = load_config(model_dir, weights_format)
            if matched:
                if (model_config.num_hidden_layers, model_config.num_key_value_heads, model_config.head_dim) != (36, 8, 128):
                    raise ValueError("LogKV budget matching requires Qwen3-8B")
                if args.dtype != "bfloat16" or args.kv_cache_granularity != "kv_head":
                    raise ValueError("LogKV budget matching uses BF16 K/V stored per KV group")
                if args.logkv_budget_k is not None and args.logkv_budget_k not in WIDTHS:
                    raise ValueError("logkv_budget_k must be 12, 24 or 48")
                args.budget_bytes = logkv_budget_bytes(args.max_seq_length, args.logkv_budget_k,
                                                       args.logkv_budget_result)
            args.max_capacity_prompt = method.budget_from_bytes(args, model_config, ELEMENT_SIZE[args.dtype])
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.error(f"Invalid KV budget or model configuration: {error}")
    method.resolve_method_args(args)
    if args.output is None:
        budget = "full" if args.method == "fullkv" else f"b{args.max_capacity_prompt}"
        if args.method != "fullkv" and args.decode_evict:
            budget += "-evict"
        args.output = str(REPO_ROOT / "outputs" / f"{args.method}-{budget}")
    if matched:
        args.logkv_budget = budget_label(args.logkv_budget_k, args.logkv_budget_result)
        args.output = str(Path(args.output) / args.logkv_budget / args.context)
    if args.suite is not None:
        args.output = str(Path(args.output) / args.suite)
    return args


def evaluation_settings(args, num_hidden_layers: int | None = None) -> dict:
    return {
        "model_backend": args.method,
        "checkpoint_dir": str(args.model),
        "tokenizer_dir": str(args.tokenizer_dir),
        "weights_format": args.weights_format,
        "suite": args.suite,
        "eval_suites": str(Path(args.eval_suites).resolve()) if args.suite else None,
        "benchmark": args.tasks,
        "include_path": args.include_path,
        "limit": args.limit,
        "max_seq_length": args.max_seq_length,
        "context": args.context,
        "rope_scaling": args.rope_scaling,
        "prefill_chunk_size": args.prefill_chunk_size,
        "long_ppl_data": os.environ.get("LONG_PPL_DATA") or args.long_ppl_data,
        "babilong_dataset": os.environ.get("BABILONG_DATASET") or args.babilong_dataset,
        "metadata": args.metadata,
        "loglikelihood_mode": args.loglikelihood_mode,
        "dtype": args.dtype,
        "hf_cache_base": args.hf_cache_base,
        "hf_offline": True,
        "output": str(args.output),
        "method_config": method.method_config(args, num_hidden_layers, args.max_seq_length),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def offline_cache_error(error: ValueError) -> RuntimeError | None:
    """Explain a task-data failure of the shared offline cache (raised before any model call), else None."""
    cache = os.environ.get("HF_DATASETS_CACHE")
    in_cache_lookup = any("packaged_modules/cache" in frame.filename.replace(os.sep, "/")
                          for frame in traceback.extract_tb(error.__traceback__))
    if isinstance(error, json.JSONDecodeError) and in_cache_lookup:
        return RuntimeError(
            f"A dataset_info.json in the offline cache under {cache} is not valid JSON (datasets parses it for "
            "every entry of the config it loads). The shared cache is read-only: report the entry instead of "
            "moving or rewriting it; see docs/BASELINE_ENVIRONMENT.md section 4.")
    if re.match(r"Feature type '\w+' not found", str(error)):
        return RuntimeError(
            f"An offline dataset entry under {cache} was written by a newer `datasets` than the installed "
            f"{importlib.metadata.version('datasets')}, so this environment has been downgraded. Evaluate in "
            "SemanticLogKV's environment (torch218) instead of converting the cache or switching data; see "
            "docs/BASELINE_ENVIRONMENT.md section 4.")
    return None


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


def rank_topology(device: str) -> dict:
    import torch

    from . import dist_utils as du

    return {"rank": du.global_rank(), "local_rank": du.local_rank(), "host": socket.gethostname(),
            "device": device, "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None}


def _git_state() -> dict:
    def run(*cmd):
        try:
            return subprocess.run(["git", "-C", str(REPO_ROOT), *cmd], capture_output=True, text=True,
                                  timeout=10, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain", "--", PACKAGE_DIR.name, "configs", "scripts")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status)}


def provenance(args, model_info: dict, hash_weights: bool) -> dict:
    model_dir, tokenizer_dir = Path(args.model).expanduser(), Path(args.tokenizer_dir).expanduser()
    weights = {}
    if hash_weights:
        if model_info.get("weights_format") == "litgpt":
            names = ["lit_model.pth"]
        else:
            names = sorted(p.name for p in model_dir.iterdir()
                           if p.suffix in (".safetensors", ".bin") and p.is_file())
        weights = {name: file_sha256(model_dir / name) for name in names}
    return {
        "weights_sha256": weights,
        "model_config_files": {name: file_sha256(model_dir / name) for name in ("config.json", "model_config.yaml")
                               if (model_dir / name).is_file()},
        "tokenizer_files": {name: file_sha256(tokenizer_dir / name) for name in TOKENIZER_FILES
                            if (tokenizer_dir / name).is_file()},
        "code_sha256": {path.name: file_sha256(path) for path in sorted(PACKAGE_DIR.glob("*.py"))},
        "git": _git_state(),
        "versions": _versions(),
        "environment": runtime_environment(),
        "cache": {key: os.environ.get(key) for key in ("HF_HOME", "HF_DATASETS_CACHE", "HF_HUB_CACHE",
                                                       "RULER_CACHE_DIR", "HF_DATASETS_OFFLINE",
                                                       "HF_HUB_OFFLINE")},
        "model": model_info,
    }


class SafeJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        try:
            import numpy as np
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.integer, np.floating)):
                return obj.item()
        except ImportError:
            pass
        try:
            import torch
            if isinstance(obj, torch.Tensor):
                return obj.detach().cpu().tolist()
            if isinstance(obj, torch.dtype):
                return str(obj)
        except ImportError:
            pass
        if isinstance(obj, (set, frozenset)):
            return list(obj)
        if isinstance(obj, bytes):
            return obj.decode("utf-8", errors="replace")
        if isinstance(obj, Path):
            return str(obj)
        if callable(obj):
            return f"<function: {getattr(obj, '__name__', str(obj))}>"
        if hasattr(obj, "__dict__"):
            return f"<{obj.__class__.__name__} object>"
        return super().default(obj)


def task_metric_rows(results: dict) -> list[dict]:
    rows = []
    for task, metrics in (results.get("results") or {}).items():
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and "_stderr" not in key:
                rows.append({"dataset": task, "metric": key, "value": value})
    return rows


def compression_report(samples: list[dict]) -> dict:
    from .metrics import summarize_compression

    return {
        "measurement_point": "request_end_before_cache_reset",
        "slot_definition": "valid stored KV entries across all layers, batches and stored heads; dense "
                           "denominator = forwarded tokens x layers x KV groups; the prompt is compressed "
                           "after prefill, later tokens are appended (with decode_evict, evicted back to "
                           "the budget after every forward)",
        "summary": summarize_compression(samples),
        "by_request_type": {kind: summarize_compression([row for row in samples if row["request_type"] == kind])
                            for kind in sorted({row["request_type"] for row in samples})},
        "samples": samples,
    }


def new_run_id(output_dir: Path) -> str:
    """Timestamp naming this run's files; never reuse one that already has results."""
    base = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id, counter = base, 1
    while (output_dir / f"eval_results_{run_id}.json").exists() or \
            (output_dir / f"resolved_eval_{run_id}.yaml").exists():
        run_id, counter = f"{base}_{counter}", counter + 1
    return run_id


def write_outputs(output_dir: Path, settings: dict, results: dict, compression_samples: list[dict],
                  speed_samples: list[dict], cache_budget: dict, prov: dict, world_size: int,
                  run_id: str) -> Path:
    from .metrics import summarize_inference_metrics

    ts = run_id
    gen_metrics = [row for rank in speed_samples for row in rank["generation"]]
    ppl_metrics = [row for rank in speed_samples for row in rank["scoring"]]
    inference_summary = summarize_inference_metrics(gen_metrics, ppl_metrics)
    for kind in ("generation", "scoring"):
        if inference_summary[kind]["requests"]:
            print(f"⏱ inference speed ({kind}, all ranks): " + json.dumps(inference_summary[kind]), flush=True)
    report = compression_report(compression_samples)
    summary = report["summary"]
    if summary["request_count"]:
        print(f"🧮 KV entries ({summary['request_count']} calls, request-end snapshot): retention "
              f"{summary['kv_retention_ratio']:.2%}, saving {summary['kv_saving_ratio']:.2%}, "
              f"compression {summary['kv_compression_factor']:.2f}x", flush=True)
    try:
        from lm_eval.utils import make_table
        print(make_table(results))
    except Exception as error:  # table printing is cosmetic
        print(f"⚠️ could not print the results table: {error}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"eval_results_{ts}.json"
    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite an earlier result: {output_file}")
    payload = {
        "timestamp": ts,
        "run_id": ts,
        "suite": settings["suite"],
        "benchmark": settings["benchmark"],
        "checkpoint_dir": settings["checkpoint_dir"],
        "model_backend": settings["model_backend"],
        "method_config": settings["method_config"],
        "max_seq_length": settings["max_seq_length"],
        "tokenizer_dir": settings["tokenizer_dir"],
        "loglikelihood_mode": settings["loglikelihood_mode"],
        "cache_budget": cache_budget,
        "kv_compression": report,
        "inference_metrics": {**inference_summary, "world_size": world_size,
                              "generate_until": gen_metrics, "loglikelihood": ppl_metrics},
        "metadata": settings["metadata"],
        "evaluation_settings": settings,
        "provenance": prov,
        "results": results,
    }
    output_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False, cls=SafeJSONEncoder) + "\n",
                           encoding="utf-8")
    print(f"✅ results saved to {output_file}")

    if compression_samples:
        columns = list(dict.fromkeys(key for row in compression_samples for key in row))
        with output_file.with_suffix(".kv_compression.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(compression_samples)
    with output_file.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "metric", "value"])
        writer.writeheader()
        writer.writerows(task_metric_rows(results))
    try:
        import pandas as pd

        with pd.ExcelWriter(output_file.with_suffix(".inference_metrics.xlsx")) as writer:
            pd.DataFrame([{"request_type": kind, **inference_summary[kind]} for kind in ("generation", "scoring")]
                         ).to_excel(writer, sheet_name="speed_summary", index=False)
            if gen_metrics:
                gen_df = pd.DataFrame(gen_metrics)
                gen_df.to_excel(writer, sheet_name="generate_until", index=False)
                gen_df["prompt_bucket"] = pd.cut(gen_df["prompt_len"], bins=[0, 1024, 4096, 8192, 16384, 32768, 999999],
                                                 labels=["0-1K", "1K-4K", "4K-8K", "8K-16K", "16K-32K", "32K+"])
                pd.DataFrame([{"prompt_bucket": str(bucket),
                               **summarize_inference_metrics(rows.to_dict("records"), [])["generation"]}
                              for bucket, rows in gen_df.groupby("prompt_bucket", observed=True)]
                             ).to_excel(writer, sheet_name="gen_by_bucket", index=False)
            if ppl_metrics:
                pd.DataFrame(ppl_metrics).to_excel(writer, sheet_name="loglikelihood", index=False)
    except Exception as error:  # optional export, the JSON keeps every row
        print(f"⚠️ inference xlsx export skipped: {error}")
    return output_file


def main(argv=None) -> None:
    args = parse_args(argv)
    weights_format = (detect_weights_format(Path(args.model).expanduser())
                      if args.weights_format == "auto" else args.weights_format)
    if args.print_config:
        try:
            layers = load_config(Path(args.model).expanduser(), weights_format).num_hidden_layers
        except (FileNotFoundError, OSError):
            layers = None
        print(json.dumps(evaluation_settings(args, layers), indent=2, ensure_ascii=False))
        return

    check_evaluation_environment()
    # HF libraries read the cache variables at import time.
    configure_hf_environment(args.hf_cache_base, offline=True)
    if args.logkv_budget or args.context in ("256k", "512k", "1m"):
        from .ruler_patch import apply_patch as apply_ruler_patch

        os.environ.setdefault("RULER_SSL_NO_VERIFY", "0")
        apply_ruler_patch()
    # The long-context task files read their data locations from these variables; the environment wins.
    for name, value in (("LONG_PPL_DATA", args.long_ppl_data), ("BABILONG_DATASET", args.babilong_dataset)):
        if value and not os.environ.get(name):
            os.environ[name] = str(value)
    import datasets
    import torch
    import torch.distributed as dist
    from lm_eval import evaluator
    from lm_eval.tasks import TaskManager

    from . import dist_utils as du
    from .data_env import install_dataset_alias_fallback, install_ruler_cache
    from .hf_cache_patch import apply_patch as skip_unfinished_downloads
    from .lm import CompressedKVLM

    install_ruler_cache()
    install_dataset_alias_fallback()
    skip_unfinished_downloads()
    config = load_config(Path(args.model).expanduser(), weights_format)
    settings = evaluation_settings(args, config.num_hidden_layers)
    output_dir = Path(args.output).expanduser().resolve()
    world = du.world_size()
    expected = os.environ.get("KV_BASELINE_EXPECTED_WORLD_SIZE")
    if expected and int(expected) != world:
        raise RuntimeError(f"Launcher expected world size {expected}, torchrun started {world} processes")
    pg_owned, group, done = False, None, False
    caching_enabled = datasets.is_caching_enabled()
    try:
        if world > 1 and not dist.is_initialized():
            dist.init_process_group(backend="gloo", timeout=timedelta(hours=12))
            pg_owned, group = True, dist.group.WORLD
        device = args.device or (f"cuda:{du.local_rank()}" if torch.cuda.is_available() else "cpu")
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
        run_id = None
        if du.is_main():
            output_dir.mkdir(parents=True, exist_ok=True)
            run_id = new_run_id(output_dir)
            (output_dir / f"resolved_eval_{run_id}.yaml").write_text(
                yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
            print(f"🚀 {args.method} | run {run_id} | tasks: {args.tasks} | window: {args.max_seq_length} | "
                  f"{json.dumps(settings['method_config'], ensure_ascii=False)}", flush=True)
        lm = CompressedKVLM(
            args.model, method.build_cache_factory(args, config.num_hidden_layers),
            tokenizer_dir=args.tokenizer_dir, max_seq_length=args.max_seq_length, device=device,
            dtype=getattr(torch, args.dtype), weights_format=weights_format,
            loglikelihood_mode=args.loglikelihood_mode, process_group=group,
            rope_scaling=args.rope_scaling, prefill_chunk_size=args.prefill_chunk_size,
        )
        # map/filter results otherwise share one cache file across ranks on the shared mount.
        # load_dataset still reads the prepared offline source cache; transforms use private temp files.
        datasets.disable_caching()
        from .ruler_dataset_cache import evaluation_sample_limit

        try:
            with evaluation_sample_limit(args.limit):
                results = evaluator.simple_evaluate(
                    model=lm, tasks=args.tasks.split(","),
                    confirm_run_unsafe_code=True, batch_size=1, metadata=settings["metadata"],
                    limit=args.limit, log_samples=True,
                    # lm-eval only forwards ``metadata`` to tasks through the TaskManager it builds itself.
                    task_manager=(TaskManager(include_path=args.include_path, metadata=settings["metadata"])
                                  if args.include_path else None),
                )
        except ValueError as error:
            explained = offline_cache_error(error)
            if explained is None:
                raise
            raise explained from error
        compression = lm.all_gather_results(lm.compression_metrics, tag="KV compression")
        speed = lm.all_gather_results([{"generation": lm.gen_metrics, "scoring": lm.ppl_metrics}],
                                      tag="inference speed")
        topology = lm.all_gather_results([rank_topology(device)], tag="topology")
        if du.is_main():
            cache_budget = {"allocation": "dynamic", "persistent_cache_bytes": None,
                            **settings["method_config"]}
            if args.method != "fullkv" and args.streaming:
                per_retained, slack = method.allocation_cost(args, config, ELEMENT_SIZE[args.dtype])
                allocated = args.max_capacity_prompt * per_retained + slack
                cache_budget.update(allocation="fixed_capacity", persistent_cache_bytes=allocated,
                                    prefill_slack_bytes=slack, bytes_per_retained_position=per_retained)
                if args.budget_bytes is not None:
                    cache_budget.update(reference_logkv_bytes=args.budget_bytes,
                                        unused_reference_bytes=args.budget_bytes - allocated)
            prov = provenance(args, lm.model_info, hash_weights=not args.no_weight_hash)
            prov.update(world_size=world, device=torch.cuda.get_device_name(device)
                        if device.startswith("cuda") else device,
                        topology={"world_size": world, "nodes": len({row["host"] for row in topology}),
                                  "ranks": topology})
            write_outputs(output_dir, settings, results, compression, speed, cache_budget, prov, world, run_id)
        done = True
    finally:
        if caching_enabled:
            datasets.enable_caching()
        if du.dist_ready() and done:
            du.wait_all_ranks("final sync")
        if pg_owned and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
