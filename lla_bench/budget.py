"""Size the reference cache from its buffers on CPU, or use measured evaluation JSON."""
import argparse
import hashlib
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from .litgpt import Config
from .litgpt.model import CausalSelfAttention
from .long_eval_plan import LENGTHS
from .model import HConfig


ULYSSES = "ulysses-k48-p1024-hybrid"
# Unique registered storage excluding shared RoPE, LogKV@4f39a5c1, B'=182.
# Long windows include 1024 generation positions. The main window does not.
ULYSSES_BYTES = {
    32768: 3_244_618_368,
    33792: 3_244_618_368,
    66560: 3_991_888_512,
    132096: 4_739_158_656,
    263168: 5_486_428_800,
    525312: 6_233_698_944,
    1049600: 6_233_698_944,
}
# Ulysses@37df00c P3 K24/P2048, excluding shared RoPE, all 36 Qwen3-8B layers.
P3_BYTES = {
    33792: 3_233_008_512,
    66560: 3_984_425_856,
    132096: 4_731_709_824,
    263168: 5_474_874_240,
    525312: 6_222_144_384,
    1049600: 6_222_144_384,
}
PUBLISHED = HConfig(hidden_size=1536, num_heads=48, num_hidden_layers=21, vocab_size=32000,
                    n_groups=1, state_size=128, head_dim=64, expand=2, conv_kernel=4,
                    layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True)
QWEN8B = HConfig(hidden_size=4096, num_heads=32, num_hidden_layers=36, vocab_size=151936,
                 n_groups=8, state_size=128, head_dim=128, expand=1, conv_kernel=4,
                 layer_norm_epsilon=1e-6, use_bias=False, use_conv_bias=True,
                 trained_levels=16, student=True, mlp_width=12288)


def word_first_bytes(cfg, window, B=128, recent=2048):
    # eval_full_word_first -> eval_long_word_first -> eval_gamma_surprisal_word_first_p1024
    # -> arc_gamma_k12_b128_p1024_2k -> arc_semantic_fast -> base. Every layer has the same cache.
    with torch.device("meta"):
        attn = CausalSelfAttention(cfg, 0)
    # The allocator requires RoPE geometry, but shared RoPE storage is excluded.
    rope = torch.empty(1, cfg.rope_n_elem, dtype=torch.bfloat16).expand(window, -1)
    cache = attn.build_log_kv_cache(1, window, device="cpu", dtype=torch.bfloat16, B=B, recent_size=recent,
        semantic_clusters=True, cluster_k_max=12, semantic_flush_granularity=recent,
        semantic_anchor_mode="mid", allocate_second_order=False, alpha_exact_tokens=1024,
        beta_novelty=True, beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_top_merge="lightest",
        gamma_level_slack=2, cos_cache=rope, sin_cache=rope)
    unique = {b.untyped_storage().data_ptr(): b.untyped_storage().nbytes() for name, b in cache.named_buffers()
              if name not in ("cos_cache", "sin_cache")}
    return cfg.n_layer * sum(unique.values())


def native_bytes(cfg, window):
    conv = (cfg.num_heads * cfg.head_dim + 2 * cfg.state_size * cfg.n_groups) * cfg.conv_kernel * 2
    matrix = cfg.num_heads * cfg.state_size * cfg.head_dim * window.bit_length() * 4
    return cfg.num_hidden_layers * (conv + matrix)


def ulysses_budget(window, measured=None, *, published=False, v2=False):
    """Compare the active architecture to dense BF16 Qwen3-8B at the full window."""
    limits = P3_BYTES if published or v2 else ULYSSES_BYTES
    if window not in limits:
        raise ValueError(f"no Ulysses reference for window {window}")
    target = limits[window]
    allocated = native_bytes(PUBLISHED if published else QWEN8B, window)
    if measured is not None and measured != allocated:
        raise ValueError(f"HAttention cache allocation mismatch: measured {measured} B, expected {allocated} B")
    if allocated > target:
        raise ValueError(f"HAttention needs {allocated} B at window {window}, above the Ulysses limit {target} B")
    layers, groups, width = QWEN8B.dense_geometry
    dense = window * layers * groups * width * 2 * 2
    return dict(
        budget_source="Ulysses@37df00c P3 K24 P2048" if published or v2 else ULYSSES,
        reference_logkv_bytes=target, target_cache_bytes=target,
        dense_reference_window_tokens=window, dense_persistent_cache_bytes=dense,
        persistent_cache_bytes=allocated, unused_reference_bytes=target - allocated,
        reference_kv_byte_compression_factor=dense / target, kv_byte_compression_factor=dense / allocated,
        kv_byte_retention_ratio=allocated / dense, kv_byte_saving_ratio=1 - allocated / dense,
    )


def verify_v2_recipe(recipe):
    """Reject smoke or reordered recipes even if the official YAML was edited in place."""
    official = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/lla_8b_v2_train.yaml").read_text())
    stages = recipe.get("stages", {})
    if (recipe != official or tuple(stages) != ("align4k", "align16k", "align32k", "kd", "cpt")
            or recipe["context_length"] != 32768 or recipe["validation_blocks"] != 128
            or stages["cpt"]["steps"] != 4000
            or sum(s["steps"] * s["global_batch_size"] * s["window"] for s in stages.values()) != 4_932_501_504):
        raise ValueError("expected the formal Qwen3-8B V2 training recipe")


def verify_v2_report(report):
    """Only complete, full-size runs may export or evaluate the V2 comparison preset."""
    recipe = report.get("recipe", {})
    verify_v2_recipe(recipe)
    stages = recipe["stages"]
    if (report.get("version") != 2 or report.get("stage") != "cpt" or report.get("actual_steps") != stages["cpt"]["steps"]):
        raise ValueError("expected the complete Qwen3-8B V2 CPT recipe")
    teacher = report.get("teacher_sha256", {})
    plan = report.get("data_plan", {})
    if (not {"config.json", "tokenizer.json", "tokenizer_config.json"}.issubset(teacher)
            or not any(name.endswith(".safetensors") for name in teacher)
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(digest)) for digest in
                   [*teacher.values(), plan.get("index_sha256"), plan.get("selection_sha256")])):
        raise ValueError("missing V2 teacher or ProLong fingerprints")
    records = report.get("training_stages", {})
    if records.keys() != stages.keys() or plan.get("stages", {}).keys() != stages.keys():
        raise ValueError("incomplete V2 stage list")
    total = 0
    for name, stage in stages.items():
        steps, batch, window = stage["steps"], stage["global_batch_size"], stage["window"]
        tokens = steps * batch * window
        total += tokens
        row = records[name]
        common = dict(steps=steps, global_batch_size=batch, input_tokens=tokens)
        data = dict(common, window=window, blocks=tokens // recipe["context_length"])
        if (not dict(common, sequence_length=window).items() <= row.items()
                or not data.items() <= plan["stages"][name].items()
                or not math.isfinite(row.get("last_loss", math.nan))
                or not 0 <= row.get("gpu_hours", math.nan) < math.inf):
            raise ValueError(f"inconsistent V2 stage record: {name}")
    blocks = total // recipe["context_length"]
    if (report.get("total_input_tokens") != total or plan.get("required_blocks") != blocks
            or plan.get("validation_blocks") != recipe["validation_blocks"]
            or plan.get("total_blocks", 0) < blocks + recipe["validation_blocks"]):
        raise ValueError("inconsistent V2 ProLong coverage")


def v2_manifest(folder, report):
    # Preflight hashes every shard once per node. Workers detect changes without
    # rereading 8B weights from shared storage on every rank for all six passes.
    assets = {}
    for name in report["files_sha256"]:
        stat = (folder / name).stat()
        assets[name] = (stat.st_size, stat.st_mtime_ns)
    return hashlib.sha256(json.dumps([report, assets], sort_keys=True).encode()).hexdigest()


def verify_ulysses_checkpoint(folder, *, v2=False):
    from .model import HAttentionLM
    from .student import checkpoint_report

    cfg = HConfig.read(folder / "config.json", None)
    if cfg != (replace(QWEN8B, v2=True) if v2 else QWEN8B):
        raise ValueError(f"expected the 32K Qwen3-8B HAttention student in {folder}")
    report = checkpoint_report(folder, verify_all=True)
    if v2:
        verify_v2_report(report)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            if report["files_sha256"][name] != report["teacher_sha256"][name]:
                raise ValueError(f"V2 tokenizer differs from the Qwen3 teacher: {name}")
    if report.get("stage") != "cpt" or report.get("actual_steps", 0) < 1:
        raise ValueError(f"expected a completed CPT export in {folder}")
    HAttentionLM.load(folder, cfg, "cpu", dtype=None)  # strict name/shape check via mmap
    if v2:
        return v2_manifest(folder, report)
    print(f"Verified Qwen3-8B HAttention CPT: {folder} ({report['actual_steps']} steps)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--reference-json", type=Path, help="actual LogKV JSON at the supplied --window")
    parser.add_argument("--window", type=int)
    parser.add_argument("--match-logkv", action="store_true",
                        help="size separate word_first comparison settings, B=2..128, recent/prefill/flush=512,1024,2048")
    args = parser.parse_args()
    native_cfg = HConfig.read(args.model_config, args.window or 32768)
    cfg = Config.from_name("Qwen3-8B-Base" if native_cfg.student else "Qwen3-1.7B-Base")
    if args.reference_json and not args.window:
        parser.error("--reference-json requires its matching --window")
    for window in ([args.window] if args.window else [32768, *(v + 1024 for v in LENGTHS.values())]):
        native = native_bytes(native_cfg, window)
        reference = (json.loads(args.reference_json.read_text())["cache_budget"]["persistent_cache_bytes"]
                     if args.reference_json else word_first_bytes(cfg, window))
        result = dict(window=window, native_persistent_bytes=native, reference_persistent_bytes=reference,
                      relative_gap=native / reference - 1)
        fixed = word_first_bytes(cfg, window, B=26, recent=512)
        result.update(fixed_logkv_B26_recent512_bytes=fixed, fixed_gap=native / fixed - 1)
        if args.match_logkv:
            sizes = []
            for recent in (512, 1024, 2048):
                for B in range(2, 129):
                    try:
                        sizes.append((word_first_bytes(cfg, window, B, recent), B, recent))
                    except ValueError as err:
                        if "budget is too small for alpha_exact_tokens" not in str(err):
                            raise
            closest, B, recent = min(sizes, key=lambda pair: abs(pair[0] - native))
            result.update(word_first_B=B, word_first_recent_prefill_flush=recent,
                          matched_logkv_bytes=closest, matched_gap=native / closest - 1)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
