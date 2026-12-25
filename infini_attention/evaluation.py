import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from lla_bench.metrics import with_ratios
from lla_bench.student import checkpoint_report
from .budget import TRAINED_SEGMENT, ulysses_budget
from .model import InfiniLM, check_base_config


MODELARTS_ROOT = Path("/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/Infini-Attention")


def verify_ulysses_checkpoint(folder, *, pre_rope=False):
    cfg = json.loads((folder / "config.json").read_text())
    check_base_config(cfg, folder)
    if cfg.get("infini_pre_rope", False) is not pre_rope:
        raise ValueError("wrong Infini memory position encoding for this evaluation")
    report = checkpoint_report(folder, verify_all=True)
    recipe = report["identity"]["recipe"]
    batch, steps = (64, 4000) if pre_rope else (128, 2000)
    if (report["method"] != "Infini-Attention" or cfg["infini_segment_length"] != TRAINED_SEGMENT
            or recipe.get("pre_rope", False) is not pre_rope
            or recipe["segment_length"] != TRAINED_SEGMENT or recipe["context_length"] != 32768
            or recipe["global_batch_size"] != batch or report["step"] != recipe["steps"] or report["step"] != steps
            or report["input_tokens"] != steps * batch * 32768):
        raise ValueError(f"expected the completed 32K Infini-Attention CPT ({steps} steps, segment 2048)")


def resolve_checkpoint(*, pre_rope=False):
    """A new evaluation job has a different MA_VJ_NAME from its training job."""
    if path := os.getenv("INFINI_CHECKPOINT_DIR"):
        candidates = [Path(path)]
    elif root := os.getenv("INFINI_OUTPUT_ROOT"):
        candidates = [Path(root) / "cpt"]
    else:
        candidates = sorted(MODELARTS_ROOT.glob("pre-rope/*/cpt" if pre_rope else "*/cpt"))
    valid = []
    for folder in candidates:
        try:
            verify_ulysses_checkpoint(folder, pre_rope=pre_rope)
        except (OSError, KeyError, ValueError, TypeError) as error:
            print(f"Invalid Infini CPT {folder}: {error}", file=sys.stderr)
        else:
            valid.append(folder)
    if len(valid) != 1:
        raise ValueError(f"Expected one complete Infini CPT, found {len(valid)}. "
                         f"Set INFINI_CHECKPOINT_DIR. Candidates: {valid or candidates or MODELARTS_ROOT}")
    return valid[0]


@dataclass
class EvalConfig:
    block_size: int
    segment_length: int
    dense_geometry: tuple
    rope_adjustments: dict | None
    inference_mlp_chunk_size: int = 2048


def load_model(folder, device, options, *, ulysses=False):
    if set(options) - {"block_size", "inference_mlp_chunk_size", "rope_adjustments"}:
        raise ValueError(f"unsupported Infini model options: {options}")
    manifest = checkpoint_report(Path(folder))
    window = int(options.get("block_size", 32768))
    yarn = options.get("rope_adjustments")
    pre_rope = os.getenv("INFINI_ULYSSES") == "pre-rope"
    segment = ulysses_budget(window, pre_rope=pre_rope)["segment_length"] if ulysses else None
    model = InfiniLM.load_local(folder, segment=segment, window=window, yarn=yarn,
                                pre_rope=pre_rope if ulysses else None, device=device).eval()
    c = model.config
    if getattr(c, "infini_pre_rope", False):
        from .triton_runtime import prepare
        prepare(model, device)
    geometry = (c.num_hidden_layers, c.num_key_value_heads, c.head_dim)
    return model, EvalConfig(window, c.infini_segment_length, geometry, yarn), manifest


def cache_budget(model, *, ulysses=False):
    caches = [layer.cache for layer in model.model.layers]
    seen = set()
    def size(names):
        total = 0
        for c in caches:
            for name in names:
                storage = getattr(c, name).untyped_storage()
                if storage.data_ptr() not in seen:
                    total += storage.nbytes()
                    seen.add(storage.data_ptr())
        return total
    local, memory = size(("k", "v")), size(("m", "z"))
    measured = dict(persistent_cache_bytes=local + memory, local_kv_bytes=local, memory_bytes=memory,
                    state_dtype="float32", local_dtype=str(caches[0].k.dtype), window=model.max_seq_length)
    if hasattr(model, "attention_backend"):
        measured["attention_backend"] = model.attention_backend
    if not ulysses:
        return measured
    plan = ulysses_budget(model.max_seq_length, pre_rope=getattr(model.config, "infini_pre_rope", False))
    if (local != plan["local_kv_bytes"] or memory != plan["memory_bytes"]
            or model.config.infini_segment_length != plan["segment_length"]):
        raise ValueError(f"Infini cache allocation mismatch: {measured}, expected {plan}")
    return {**plan, **measured}


def snapshot(model, processed):
    c = model.config
    caches = [layer.cache for layer in model.model.layers]
    if any(cache.count != processed for cache in caches):
        raise ValueError("cache position disagrees with actual forwarded tokens")
    groups = caches[0].k.shape[0] * c.num_hidden_layers * c.num_key_value_heads
    dense = processed * groups
    slots = (processed % c.infini_segment_length) * groups
    local = slots * 2 * c.head_dim * caches[0].k.element_size()
    memory = sum(cache.m.nbytes + cache.z.nbytes for cache in caches) if processed >= c.infini_segment_length else 0
    return with_ratios(dict(processed_tokens=processed, dense_slots=dense,
                            dense_kv_bytes=dense * 2 * c.head_dim * 2, local_kv_slots=slots,
                            live_local_kv_bytes=local, live_memory_bytes=memory, live_state_bytes=local + memory))
