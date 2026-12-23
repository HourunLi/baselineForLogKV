"""Real P3 buffers per Qwen3-8B layer (excluding shared RoPE), Ulysses@37df00c."""
NAME = "CentroidKV"
TURNS_ONLY = False
P3_LAYER_BYTES = {
    33792: 89805792, 66560: 110678496, 132096: 131436384,
    263168: 152079840, 525312: 172837344, 1049600: 172837344,
}


def budget_plan(window):
    target = P3_LAYER_BYTES[window] * 36
    dense = 36 * 8 * 512 * window
    capacity = target // (36 * 8 * 512)
    return dict(kv_budget_source="Ulysses@37df00c P3 K24 P2048", kv_budget_bytes=target,
                dense_cache_bytes=dense, target_compression_factor=dense / target,
                kv_capacity_per_layer=capacity, projected_cache_bytes=capacity * 36 * 8 * 512)
