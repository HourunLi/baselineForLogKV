"""Evaluate PyramidKV, LogKV and dense with backend-specific weights on the same reference length passes."""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from ._vendor.niahlogkv import long_eval_plan as reference
from .full_eval_data import configure_ppl_sources
from .logkv_budget import KV_BYTES_PER_LAYER_TOKEN, LAYERS, ULYSSES, WIDTHS, budget_label, logkv_budget_bytes
from .data_env import configure_hf_environment, DEFAULT_HF_CACHE_BASE
from .options import PyramidKVSettings, matched_capacities
from .evaluate import check_evaluation_environment, file_sha256, runtime_environment

BASELINE_ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("pyramidkv", "logkv", "dense")

ROOT = Path(__file__).parent / "_vendor/niahlogkv"
CONFIGS = BASELINE_ROOT / "configs/niah"
MAIN_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]


def stages(args):
    lists = yaml.safe_load((CONFIGS / "tasks.yaml").read_text())
    native_main, native_niah = lists["main"], lists["niah"]
    selected = args.lengths.lower()
    ultra_only = {name for name in selected.replace(",", " ").split()} <= {"512k", "1m"}
    include_main = args.main if args.main is not None else not ultra_only
    full_8b = args.model_size == "8b"
    suites = args.suites or (",".join(reference.SUITES) if full_8b or ultra_only else "")
    rows = []

    def add(folder, tasks, overrides, lengths, limit, optional=()):
        if tasks:
            rows.append(dict(folder=folder, benchmark=",".join(tasks), config_overrides=overrides,
                             lengths=lengths, limit=limit, optional=list(optional)))

    if include_main:
        if not args.niah_only:
            add("main", native_main, {"block_size": 32768}, MAIN_LENGTHS, args.limit,
                () if full_8b else ("niah_turns_32k", "long_ppl_books_32k"))
        add("niah", native_niah, {"block_size": 32768}, MAIN_LENGTHS, args.limit)
    if selected != "none":
        skip = reference.measured(",".join([] if args.niah_only else native_main),
                                  ",".join(native_niah), MAIN_LENGTHS) if include_main else []
        base = {"rope_adjustments": None} if full_8b else {}
        for p in reference.plan(selected, suites, args.yarn_mode, args.niah_only, base_overrides=base, skip=skip):
            for group in ("main", "niah"):
                add(f"{p['output_dir']}/{group}", p[group], p["config_overrides"], p["ruler_lengths"],
                    args.limit or args.long_limit, p["optional"] if group == "main" else [])
    if not rows:
        raise ValueError("No evaluation stages selected")
    return rows


def run_stage(args, row, config, model, tokenizer, output):
    check_evaluation_environment()
    configure_hf_environment(os.getenv("PYRAMIDKV_HF_CACHE") or os.getenv("HF_HOME") or DEFAULT_HF_CACHE_BASE)
    os.environ.setdefault("RULER_SSL_NO_VERIFY", "0")
    tasks = row["benchmark"].split(",")
    ruler = any(task.startswith(("niah_", "ruler_")) for task in tasks)
    if ruler:
        # lm-eval tries to download punkt_tab on import even in HF offline mode.
        import nltk
        try:
            nltk.data.find("tokenizers/punkt_tab/english/")
        except LookupError:
            raise FileNotFoundError(f"Offline RULER needs {os.environ['NLTK_DATA']}/tokenizers/punkt_tab/english/") from None
    from ._vendor.niahlogkv import eval as evaluator

    if args.model_size == "8b":
        configure_ppl_sources(max(row["lengths"]))
    os.environ["EVAL_OPTIONAL_TASKS"] = ",".join(row["optional"])
    needs_metadata = ruler or any(task.startswith(("long_ppl", "infinitebench")) for task in tasks)
    kwargs = dict(checkpoint_dir=model, tokenizer_dir=tokenizer, arch_name=config["arch_name"],
                  output_path=str(output / row["folder"]), benchmark=row["benchmark"], limit=row["limit"],
                  config_overrides=row["config_overrides"],
                  metadata={"pretrained": tokenizer, "max_seq_lengths": row["lengths"]} if needs_metadata else None)
    if args.backend == "dense":
        kwargs["log_kv_dense_mode"] = True
    elif "kv_budget_bytes" in row:
        kwargs.update(log_kv_alpha_exact_tokens=0, log_kv_gamma_cue_tokens=0)
    else:
        kwargs.update({k: v for k, v in config.items() if k.startswith("log_kv_")})
    contract = resolved = None
    if int(os.environ.get("RANK", "0")) == 0:
        checkpoint = Path(evaluator._resolve_checkpoint_dir(model))
        kwargs["checkpoint_dir"] = str(checkpoint)  # rank zero broadcasts this step inside eval.main
        binary = evaluator._checkpoint_file_for_loading(checkpoint / "lit_model.pth")
        digest = file_sha256(binary)
        # Pin the selected step for this launch even if another checkpoint arrives later.
        record = dict(checkpoint_dir=str(checkpoint), binary=str(binary), lit_model_sha256=digest,
                      weight_role=args.weight_role)
        architecture = evaluator._config_for_evaluation(str(checkpoint), row["config_overrides"], config["arch_name"])
        evaluator._configure_inference_memory(architecture, row["config_overrides"])
        tokenizer_files = {p.name: file_sha256(p) for p in Path(tokenizer).iterdir()
                           if p.is_file() and p.suffix in (".json", ".model", ".txt", ".jinja")}
        contract = dict(protocol="niahLogKV", source_weight_sha256=digest, evaluated_model=record,
                        effective_model_config=asdict(architecture),
                        source_config_files={p.name: file_sha256(p) for p in [checkpoint/"model_config.yaml"]
                                             if p.is_file()}, tokenizer_files=tokenizer_files,
                        evaluation_code={str(p.relative_to(ROOT)): file_sha256(p) for p in ROOT.rglob("*")
                                         if p.is_file() and "__pycache__" not in p.parts},
                        compatibility_code={p: file_sha256(Path(__file__).with_name(p)) for p in
                                            ("niah.py", "full_eval_data.py", "niah_cache.py", "compressor.py", "kv_cache.py", "logkv_budget.py")},
                        versions={p: importlib.metadata.version(p) for p in
                                  ("torch", "lm-eval", "datasets", "transformers", "tokenizers", "pyarrow")},
                        cache={k: os.getenv(k) for k in ("HF_HOME", "HF_DATASETS_CACHE", "HF_HUB_CACHE",
                              "RULER_CACHE_DIR", "RULER_DATASET_CACHE_DIR", "RULER_LONG_SAMPLES", "LONG_PPL_DATA",
                              "LONG_PPL_BOOKS", "LONG_PPL_DOCS", "BABILONG_DIR", "BABILONG_DATASET", "LONGBENCH2_DIR", "INFINITEBENCH_DIR")},
                        benchmark=kwargs["benchmark"], metadata=kwargs["metadata"], limit=kwargs["limit"],
                        max_seq_length=row["config_overrides"]["block_size"],
                        rope_adjustments=row["config_overrides"].get("rope_adjustments"))
        resolved = dict(stage=row, reference_config=config, environment=runtime_environment(), evaluated_model=record)
    from .niah_cache import install_backend
    install_backend(evaluator, args.backend, dict(comparison_contract=contract, resolved_eval=resolved), config["pyramidkv"],
                    capacity_per_layer=row.get("kv_capacity_per_layer"),
                    target_cache_bytes=row.get("kv_budget_bytes"),
                    expected_schedule=row.get("kv_entries_per_layer"))
    folder = Path(kwargs["output_path"])
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)
    evaluator.main(**kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="niahLogKV experiment YAML")
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("--reference", choices=("baseline", "word_first", "word_first_query", "word_first_query_dual"),
                        default="baseline", help="reference eval_full_<method> preset for LogKV and budget sizing")
    parser.add_argument("--model-size", choices=("1.7b", "8b"))
    parser.add_argument("--model", type=Path, help="Pin one LitGPT checkpoint (default: original Qwen Base for PyramidKV, gamma CPT for LogKV/dense)")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--lengths", default=os.getenv("EVAL_LENGTHS"))
    parser.add_argument("--suites", default=os.getenv("EVAL_SUITES"), help="comma-separated long-context suites")
    parser.add_argument("--main", action=argparse.BooleanOptionalAction)
    parser.add_argument("--niah-only", action="store_true", default=os.getenv("NIAH_ONLY") == "1")
    parser.add_argument("--yarn-mode", choices=("per_length", "fixed"), default=os.getenv("YARN_MODE","per_length"))
    parser.add_argument("--limit", type=int, default=os.getenv("LIMIT"))
    parser.add_argument("--long-limit", type=int, default=os.getenv("LONG_EVAL_LIMIT"))
    parser.add_argument("--output", type=Path)
    budget_source = parser.add_mutually_exclusive_group()
    budget_source.add_argument("--logkv-budget-k", type=int, choices=tuple(WIDTHS),
                               help="Match the Qwen3-8B LogKV v2 real-int8 cache at each selected window")
    budget_source.add_argument("--logkv-budget-result", type=Path,
                               help="Match cache_budget.persistent_cache_bytes from one Qwen3-8B LogKV evaluation JSON")
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--stage", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    path = args.config or CONFIGS / f"qwen{args.model_size or '1.7b'}.yaml"
    config = yaml.safe_load(path.read_text())
    if config.get("protocol") != "niahlogkv":
        parser.error(f"{path}: expected protocol: niahlogkv")
    size = config["model_size"]
    if size not in ("1.7b", "8b") or config["arch_name"] != f"Qwen/Qwen3-{size.upper()}-Base":
        parser.error(f"{path}: model_size and arch_name must select the same supported Qwen3 Base")
    if args.model_size and args.model_size != size:
        parser.error("--model-size conflicts with the selected YAML")
    args.model_size = size
    if "main" in config and not isinstance(config["main"], bool):
        parser.error(f"{path}: main must be a YAML boolean")
    if args.main is None:
        args.main = config.get("main")
    if args.main is None and "EVAL_MAIN" in os.environ:
        args.main = os.environ["EVAL_MAIN"] == "1"
    args.backend = args.backend or config["backend"]
    if args.backend not in BACKENDS:
        parser.error(f"{path}: unknown backend {args.backend}")
    args.lengths = args.lengths or ",".join(config["eval_lengths"])
    if args.long_limit is None:
        args.long_limit = config["long_limit"]
    settings = config["pyramidkv"]
    try:
        for key in ("window_size", "kernel_size", "beta", "prefill_chunk_size"):
            if type(settings[key]) is not int or settings[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        # Validate selection options without loading torch or opening a checkpoint.
        PyramidKVSettings(1, settings["window_size"] + 1, streaming=True,
                          **{k: v for k, v in settings.items() if k != "prefill_chunk_size"})
    except (ValueError, KeyError, TypeError) as error:
        parser.error(f"{path}: invalid PyramidKV settings: {error}")
    if args.long_limit < 1 or (args.limit is not None and args.limit < 1):
        parser.error("sample limits must be positive")
    try:
        rows = stages(args)
    except ValueError as error:
        parser.error(str(error))
    budgets = config.get("budget_by_length")
    source = None
    if args.backend == "pyramidkv" and args.model_size == "8b" and budgets is None:
        k = args.logkv_budget_k if args.logkv_budget_k is not None else config.get("logkv_budget_k")
        if k is not None and k not in WIDTHS:
            parser.error("logkv_budget_k must be 12, 24 or 48")
        if config.get("logkv_budget", ULYSSES) != ULYSSES:
            parser.error(f"Unknown logkv_budget: {config['logkv_budget']}")
        source = budget_label(k, args.logkv_budget_result)
        try:
            for row in rows:
                window = row["config_overrides"]["block_size"]
                target = logkv_budget_bytes(window, k, args.logkv_budget_result)
                entries = matched_capacities(LAYERS, window, target // KV_BYTES_PER_LAYER_TOKEN,
                                             settings["window_size"], settings["beta"])
                row.update(kv_budget_source=source, kv_budget_bytes=target, kv_entries_per_layer=entries)
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.error(f"Invalid LogKV budget: {error}")
    elif (args.logkv_budget_k is not None or args.logkv_budget_result is not None
          or (args.backend == "pyramidkv" and ("logkv_budget_k" in config or "logkv_budget" in config))):
        parser.error("LogKV byte matching requires 8B PyramidKV without budget_by_length")
    if budgets is not None and args.backend == "pyramidkv":
        if not isinstance(budgets, dict):
            parser.error("budget_by_length must map nominal context lengths to KV capacities")
        for row in rows:
            length = max(row["lengths"])
            capacity = budgets.get(length)
            if type(capacity) is not int or not settings["window_size"] < capacity <= length:
                parser.error(f"invalid or missing KV capacity for length {length}")
            row["kv_capacity_per_layer"] = capacity
    # These eval_full configurations inherit the same gamma checkpoint and change only admission.
    if args.reference != "baseline":
        config["log_kv_gamma_surprisal"] = "word_first"
    if args.reference in ("word_first_query", "word_first_query_dual"):
        config.update(log_kv_gamma_query_cue=True, log_kv_gamma_cue_guard=True)
    if args.reference == "word_first_query_dual":
        config["log_kv_gamma_query_pool_tokens"] = 512
    base_weights = args.backend == "pyramidkv"
    default_checkpoint = config["ckpt_dir" if base_weights else "save_path"]
    args.weight_role = "explicit" if args.model else ("base" if base_weights else "cpt")
    model = str((args.model or Path(default_checkpoint)).resolve())
    tokenizer = str((args.tokenizer or Path(config["ckpt_dir"])).resolve())
    output = (args.output or BASELINE_ROOT/"outputs/niahlogkv"/args.model_size/args.reference/args.backend).resolve()
    if source is not None:
        output = output / source
    if args.print_config:
        print(json.dumps(dict(checkpoint=model, weight_role=args.weight_role, tokenizer=tokenizer, backend=args.backend,
                              reference_config=config, output=str(output), stages=rows), indent=2))
    elif args.stage is not None:
        run_stage(args, rows[args.stage], config, model, tokenizer, output)
    else:
        nodes = int(os.getenv("MA_NUM_HOSTS") or os.getenv("GROUP_WORLD_SIZE") or 1)
        gpus = os.getenv("MA_NUM_GPUS") or os.getenv("NPROC_PER_NODE") or "1"
        rendezvous = ["--standalone"]
        if nodes > 1:
            rank = os.getenv("VC_TASK_INDEX") or os.environ["NODE_RANK"]
            rendezvous = ["--nnodes", str(nodes), "--node_rank", rank, "--master_addr", os.environ["MASTER_ADDR"]]
            base_port = int(os.getenv("EVAL_MASTER_PORT") or os.getenv("MASTER_PORT") or 6001)
            if not 1 <= base_port <= 65536 - len(rows):
                parser.error("the rendezvous port range for the selected stages exceeds 1..65535")
        for i, row in enumerate(rows):
            print(f"Running {row['folder']} in {output}", flush=True)
            stage_port = ["--master_port", str(base_port + i)] if nodes > 1 else []
            subprocess.run([sys.executable, "-m", "torch.distributed.run", *rendezvous, *stage_port, "--nproc_per_node", gpus,
                            "-m", "pyramidkv.niah", *sys.argv[1:], "--stage", str(i)], check=True)


if __name__ == "__main__":
    main()
