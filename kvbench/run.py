"""Evaluate one frozen Qwen3-8B baseline on the offline LogKV protocol."""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

from ._vendor.niahlogkv import long_eval_plan as reference
from .full_eval_data import configure_ppl_sources
from .runtime import (configure_hf_environment, DEFAULT_HF_CACHE_BASE, check_evaluation_environment,
                      checkpoint_sha256, file_sha256, runtime_environment)
from .budget import NAME, P3_256K_BYTES, budget_plan, TURNS_ONLY

BASELINE_ROOT = Path(__file__).resolve().parents[1]

ROOT = Path(__file__).parent / "_vendor/niahlogkv"
CONFIGS = BASELINE_ROOT / "configs/niah"
MAIN_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]


def stages(args, config):
    lists = yaml.safe_load((CONFIGS / "tasks.yaml").read_text())
    native_main, native_niah = lists["main"], lists["niah"]
    rows = []

    def add(folder, tasks, overrides, lengths, limit):
        if tasks:
            rows.append(dict(folder=folder, benchmark=",".join(tasks), config_overrides=overrides,
                             lengths=lengths, limit=limit, turn_reserve=1024,
                             suffix_reserve=1024 if folder.split("/")[-1] == "niah" else 4352,
                             **budget_plan(overrides["block_size"], p3_256k_bprime=args.p3_256k_bprime)))

    # Explicit CLI selections take precedence over the YAML's combined plan.
    if args.main or (config.get("eval_main", False) and not args.lengths and not args.suites):
        add("main", ["niah_turns_32k"] if TURNS_ONLY else native_main,
            {"block_size": 33792, "rope_adjustments": None}, MAIN_LENGTHS, args.limit)
        if not TURNS_ONLY:
            add("niah", native_niah, {"block_size": 33792, "rope_adjustments": None}, MAIN_LENGTHS, args.limit)
    if not args.main:
        lengths = args.lengths or ",".join(config["eval_lengths"])
        suites = "turns" if TURNS_ONLY else args.suites or ",".join(reference.SUITES)
        for p in reference.plan(lengths.lower(), suites, "per_length", base_overrides={"rope_adjustments": None}):
            if args.p3_256k_bprime is not None:
                p["niah"] = [t for t in p["niah"] if t.startswith("niah_") or t in ("ruler_cwe", "ruler_fwe")]
            for group in ("main", "niah"):
                add(f"{p['output_dir']}/{group}", p[group], p["config_overrides"], p["ruler_lengths"],
                    args.limit or args.long_limit)
    if not rows:
        raise ValueError("No evaluation stages selected")
    return rows


def select_checkpoint(evaluator, model, tokenizer, *, explicit):
    """Match the pinned A6 Base export. Only --model may opt into a training directory."""
    checkpoint = Path(evaluator._resolve_checkpoint_dir(model)) if explicit else Path(model)
    if not (checkpoint / "lit_model.pth").is_file():
        raise FileNotFoundError(f"Missing pinned weights: {checkpoint / 'lit_model.pth'}")
    evaluator._probe_tokenizer_dir(str(checkpoint), tokenizer)
    return checkpoint


def run_stage(args, row, config, model, tokenizer, output):
    check_evaluation_environment()
    configure_hf_environment(os.getenv("BASELINE_HF_CACHE") or os.getenv("HF_HOME") or DEFAULT_HF_CACHE_BASE)
    os.environ.setdefault("RULER_SSL_NO_VERIFY", "0")
    tasks = row["benchmark"].split(",")
    ruler = any(task.startswith(("niah_", "ruler_")) for task in tasks)
    if ruler:
        # lm-eval's prepare_niah attempts a download on import, even in HF offline mode.
        import nltk
        try:
            nltk.data.find("tokenizers/punkt_tab/english/")
        except LookupError:
            raise FileNotFoundError(f"Offline RULER needs {os.environ['NLTK_DATA']}/tokenizers/punkt_tab/english/") from None
    from ._vendor.niahlogkv import eval as evaluator

    configure_ppl_sources(max(row["lengths"]))
    os.environ["EVAL_OPTIONAL_TASKS"] = ""
    needs_metadata = ruler or any(task.startswith(("long_ppl", "infinitebench")) for task in tasks)
    kwargs = dict(checkpoint_dir=model, tokenizer_dir=tokenizer, arch_name=config["arch_name"],
                  output_path=str(output / row["folder"]), benchmark=row["benchmark"], limit=row["limit"],
                  config_overrides=row["config_overrides"],
                  metadata={"pretrained": tokenizer, "max_seq_lengths": row["lengths"]} if needs_metadata else None)
    kwargs.update(log_kv_alpha_exact_tokens=0, log_kv_gamma_cue_tokens=0)
    contract = resolved = None
    if int(os.environ.get("RANK", "0")) == 0:
        checkpoint = select_checkpoint(evaluator, model, tokenizer, explicit=args.model is not None)
        kwargs["checkpoint_dir"] = str(checkpoint)  # rank zero broadcasts this step inside eval.main
        binary = evaluator._checkpoint_file_for_loading(checkpoint / "lit_model.pth")
        digest = checkpoint_sha256(Path(binary))
        # Pin the selected step for this launch even if another checkpoint arrives later.
        record = dict(checkpoint_dir=str(checkpoint), binary=str(binary), lit_model_sha256=digest,
                      weight_role=args.weight_role, tokenizer_dir=tokenizer,
                      tokenizer_role="explicit" if args.tokenizer else "base")
        architecture = evaluator._config_for_evaluation(str(checkpoint), row["config_overrides"], config["arch_name"])
        if (architecture.n_layer, architecture.n_query_groups, architecture.head_size,
                architecture.n_head, architecture.norm_qk) != (36, 8, 128, 32, True):
            raise ValueError("Expected Qwen3-8B-Base LitGPT checkpoint with Q/K norm")
        evaluator._configure_inference_memory(architecture, row["config_overrides"])
        tokenizer_files = {p.name: file_sha256(p) for p in Path(tokenizer).iterdir()
                           if p.is_file() and p.suffix in (".json", ".model", ".txt", ".jinja")}
        contract = dict(protocol="niahLogKV", query_visibility=config["protocol"],
                        source_weight_sha256=digest, evaluated_model=record,
                        effective_model_config=asdict(architecture),
                        source_config_files={p.name: file_sha256(p) for p in [checkpoint/"model_config.yaml"]
                                             if p.is_file()}, tokenizer_files=tokenizer_files,
                        evaluation_code={str(p.relative_to(ROOT)): file_sha256(p) for p in ROOT.rglob("*")
                                         if p.is_file() and "__pycache__" not in p.parts},
                        compatibility_code={str(p.relative_to(ROOT.parent.parent)): file_sha256(p)
                                            for p in ROOT.parent.parent.rglob("*.py") if ROOT not in p.parents},
                        versions={p: importlib.metadata.version(p) for p in
                                  ("torch", "lm-eval", "datasets", "transformers", "tokenizers", "pyarrow", "flash-attn", "triton")},
                        cache={k: os.getenv(k) for k in ("HF_HOME", "HF_DATASETS_CACHE", "HF_HUB_CACHE",
                              "RULER_CACHE_DIR", "RULER_DATASET_CACHE_DIR", "RULER_LONG_SAMPLES", "LONG_PPL_DATA",
                              "LONG_PPL_BOOKS", "LONG_PPL_DOCS", "BABILONG_DIR", "BABILONG_DATASET", "LONGBENCH2_DIR", "INFINITEBENCH_DIR")},
                        task_manifest_sha256=file_sha256(CONFIGS / "tasks.yaml"),
                        experiment_yaml_sha256=file_sha256(args.config),
                        benchmark=kwargs["benchmark"], metadata=kwargs["metadata"], limit=kwargs["limit"],
                        max_seq_length=row["config_overrides"]["block_size"],
                        rope_adjustments=row["config_overrides"].get("rope_adjustments"))
        resolved = dict(stage=row, reference_config=config, environment=runtime_environment(), evaluated_model=record)
    from .adapter import install_backend
    install_backend(evaluator, row, dict(comparison_contract=contract, resolved_eval=resolved))
    folder = Path(kwargs["output_path"])
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)
    evaluator.main(**kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--model", type=Path, help="Override the LitGPT weight directory")
    parser.add_argument("--tokenizer", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lengths", help="Comma-separated long lengths, e.g. 128k,512k,1m")
    mode.add_argument("--main", action="store_true", help="Run the native 32K evaluation only")
    mode.add_argument("--p3-256k-bprime", type=int, choices=P3_256K_BYTES,
                      help="Run only 256K NIAH-8 and Aggregation at the selected LogKV P3 budget")
    parser.add_argument("--suites", help="Comma-separated subset of the seven long suites")
    parser.add_argument("--limit", type=int, default=os.getenv("LIMIT"))
    parser.add_argument("--long-limit", type=int, default=os.getenv("LONG_EVAL_LIMIT"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--stage", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.p3_256k_bprime is not None:
        if args.suites is not None:
            parser.error("--p3-256k-bprime fixes the RULER subset. Omit --suites")
        args.lengths, args.suites = "256k", "ruler"
    config = yaml.safe_load(args.config.read_text())
    if config["method"] != NAME or config["arch_name"] != "Qwen/Qwen3-8B-Base":
        parser.error(f"Expected {NAME} on Qwen3-8B-Base")
    if config.setdefault("protocol", "query_agnostic") != "query_agnostic":
        parser.error("Expected the query_agnostic evaluation protocol")
    if args.suites and (args.main or TURNS_ONLY):
        parser.error("--suites is only available for full long-context methods")
    if args.long_limit is None:
        args.long_limit = config["long_limit"]
    if any(value is not None and value < 1 for value in (args.long_limit, args.limit)):
        parser.error("sample limits must be positive")
    rows = stages(args, config)
    default_checkpoint = config["ckpt_dir"]
    args.weight_role = "explicit" if args.model else "base"
    model = str((args.model or Path(default_checkpoint)).resolve())
    tokenizer = str((args.tokenizer or Path(config["ckpt_dir"])).resolve())
    output = (args.output or BASELINE_ROOT / "outputs" / NAME / config["protocol"] / args.weight_role).resolve()
    if args.p3_256k_bprime is not None:
        output = output / rows[0]["kv_budget_source"]
    if args.print_config:
        print(json.dumps(dict(checkpoint=model, weight_role=args.weight_role, tokenizer=tokenizer, backend=NAME,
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
        # Share compact PPL selections across this launch's stages without writing to shared assets.
        with tempfile.TemporaryDirectory(prefix="kvbench-ppl-") as scratch:
            for i, row in enumerate(rows):
                print(f"Running {row['folder']} in {output}", flush=True)
                stage_port = ["--master_port", str(base_port + i)] if nodes > 1 else []
                subprocess.run([sys.executable, "-m", "torch.distributed.run", *rendezvous, *stage_port,
                                "--nproc_per_node", gpus, "-m", "kvbench.run", *sys.argv[1:], "--stage", str(i)],
                               env={**os.environ, "BASELINE_PPL_SCRATCH": scratch}, check=True)


if __name__ == "__main__":
    main()
