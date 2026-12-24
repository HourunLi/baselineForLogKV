"""Real P3 buffers per Qwen3-8B layer (excluding shared RoPE), Ulysses@37df00c."""
from . import method

NAME = method.NAME
P3_LAYER_BYTES = {
    33792: 89805792, 66560: 110678496, 132096: 131436384,
    263168: 152079840, 525312: 172837344, 1049600: 172837344,
}


def budget_plan(window, reserve):
    target = P3_LAYER_BYTES[window] * 36
    dense = 36 * 8 * 512 * window
    cache_plan = method.plan(window, target, 36, 8, 128, reserve)
    allocated = cache_plan["allocated_bytes"]
    if allocated > target:
        raise ValueError(f"{NAME} requires {allocated} bytes, exceeding the P3 budget of {target}")
    return dict(kv_budget_source="Ulysses@37df00c P3 K24 P2048", kv_budget_bytes=target,
                dense_cache_bytes=dense, target_compression_factor=dense / target,
                projected_cache_bytes=allocated, cache_plan=cache_plan, suffix_reserve=reserve)
