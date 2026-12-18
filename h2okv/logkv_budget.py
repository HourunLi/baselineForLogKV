"""Qwen3-8B reference budgets, one sequence across all layers and KV groups."""
from __future__ import annotations

import json
from pathlib import Path

ULYSSES = "ulysses-k48-p1024-hybrid"
WIDTHS = {12: 695, 24: 347, 48: 173}
HEADS = 8
LAYERS = 36
KV_BYTES_PER_LAYER_TOKEN = HEADS * 2 * 128 * 2


def budget_label(k: int | None, result_path: Path | None) -> str:
    if result_path is not None:
        return f"matched-{Path(result_path).stem}"
    return ULYSSES if k is None else f"logkv-v2-int8-k{k}"


def logkv_budget_bytes(window: int, k: int | None = None, result_path: Path | None = None) -> int:
    if result_path is not None:
        budget = json.loads(Path(result_path).read_text())["cache_budget"]
        if (budget.get("dense_reference_window_tokens") != window
                or budget.get("dense_persistent_cache_bytes") != LAYERS * window * KV_BYTES_PER_LAYER_TOKEN):
            raise ValueError("LogKV result must use the same Qwen3-8B BF16 Full KV window")
        actual = budget.get("persistent_cache_bytes")
        if type(actual) is not int or actual <= 0:
            raise ValueError("LogKV result has no positive persistent_cache_bytes")
        return actual

    nominal = window if window == 32768 else window - 1024
    if nominal not in (32768, 65536, 131072, 262144, 524288, 1048576):
        raise ValueError(f"Unsupported LogKV reference window: {window}")
    recent = 2048
    if k is None:
        # HourunLi/LogKV Ulysses@4f39a5c1, eval_ulysses_k12_checkpoint_k48_p1024_hybrid.
        # Alpha shares one int64 position and one validity byte across groups.
        k, width = 48, 182
        archived = window - recent - 1024
        exact_pool = 1024 * (HEADS * 272 + 9)
    else:
        # Legacy v2 D44/D45: variable group quotas and a flat pool with int32 offsets.
        width = WIDTHS[k]
        archived = window - recent - 512
        exact_pool = 32768 * 281 + 36
    private = 1
    while private < 6 and k * width * (2**private - 1 + 2**(private - 1)) < archived:
        private += 1
    # All distinct registered buffers except shared RoPE. A ladder row stores
    # 272 bytes of group-32 INT8 K/V with scales and 25 bytes of metadata.
    ladder = HEADS * k * (private + 1) * (297 * width + 2) + 2 * HEADS * k * width
    recent_pool = 2 * recent * (3 * HEADS * 128 * 2 + 8)
    routing = HEADS * (537 * k + 4 * k * k + 4)
    return LAYERS * (ladder + exact_pool + recent_pool + routing)


def streaming_budget(target_bytes: int, chunk: int, lanes: int = LAYERS * HEADS, kv_bytes: int = 512):
    """Reserve K/V append space in every layer, then charge each retained K/V plus its FP32 score."""
    slack = lanes * chunk * kv_bytes
    per_position = lanes * (kv_bytes + 4)
    capacity = (target_bytes - slack) // per_position
    if capacity < 2:
        raise ValueError(f"{target_bytes} bytes cannot fit a {chunk}-token block and H2O retained slots")
    return capacity, per_position, slack
