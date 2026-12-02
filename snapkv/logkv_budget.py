"""Qwen3-8B LogKV v2 reference budgets for same-window KV comparisons."""
import json
from pathlib import Path

WIDTHS = {12: 695, 24: 347, 48: 173}
HEADS = 8
LAYERS = 36
KV_BYTES_PER_LAYER_TOKEN = HEADS * 2 * 128 * 2


def logkv_budget_bytes(window: int, k: int = 12, result_path: Path | None = None) -> int:
    if result_path is not None:
        budget = json.loads(Path(result_path).read_text())["cache_budget"]
        if (budget.get("dense_reference_window_tokens") != window
                or budget.get("dense_persistent_cache_bytes") != LAYERS * window * KV_BYTES_PER_LAYER_TOKEN):
            raise ValueError("LogKV result must use the same Qwen3-8B BF16 Full KV window")
        actual = budget.get("persistent_cache_bytes")
        if type(actual) is not int or actual <= 0:
            raise ValueError("LogKV result has no positive persistent_cache_bytes")
        return actual

    # D44/D45 direct_int8, batch 1. With the 512–4096 minimum group quotas,
    # the six supported windows all have the same number of levels for each K.
    nominal = window if window == 32768 else window - 1024
    if nominal not in (32768, 65536, 131072, 262144, 524288, 1048576):
        raise ValueError(f"Unsupported LogKV v2 reference window: {window}")
    width = WIDTHS[k]
    recent = 2048
    archived = window - recent - 512
    private = 1
    while private < 6 and k * width * (2**private - 1 + 2**(private - 1)) < archived:
        private += 1
    # See LogKV docs/logkv-v2.md (D44/D45). Charge all registered buffers,
    # including the flat exact pool, recent raw/rotated K and routing metadata.
    ladder = HEADS * k * (private + 1) * (297 * width + 2) + 2 * HEADS * k * width
    exact_pool = 32768 * 281 + 36
    recent_pool = 2 * recent * (3 * HEADS * 128 * 2 + 8)
    routing = HEADS * (537 * k + 4 * k * k + 4)
    return LAYERS * (ladder + exact_pool + recent_pool + routing)
