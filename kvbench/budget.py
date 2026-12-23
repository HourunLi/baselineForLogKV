"""Real P3 buffers per Qwen3-8B layer (excluding shared RoPE), Ulysses@37df00c."""
NAME = "CascadingKV"
TURNS_ONLY = False
P3_LAYER_BYTES = {
    33792: 89805792, 66560: 110678496, 132096: 131436384,
    263168: 152079840, 525312: 172837344, 1049600: 172837344,
}


def budget_plan(window):
    target = P3_LAYER_BYTES[window] * 36
    dense = 36 * 8 * 512 * window
    capacity = 64 + ((target // (36 * 8) - 64 * 512) // 514 // 8) * 8
    projected = 36 * 8 * (capacity * 512 + (capacity - 64) * 2)
    return dict(kv_budget_source="Ulysses@37df00c P3 K24 P2048", kv_budget_bytes=target,
                dense_cache_bytes=dense, target_compression_factor=dense / target,
                kv_capacity_per_layer=capacity, projected_cache_bytes=projected)
