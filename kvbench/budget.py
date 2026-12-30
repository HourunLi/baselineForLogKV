"""Real P3 buffers per Qwen3-8B layer (excluding shared RoPE), Ulysses@37df00c."""
from . import method

NAME = method.NAME
P3_LAYER_BYTES = {
    33792: 89805792, 66560: 110678496, 132096: 131436384,
    263168: 152079840, 525312: 172837344, 1049600: 172837344,
}


# LogKV P3 K24, W=P=2048, 256K RULER persistent_cache_bytes across all 36 layers.
P3_256K_BYTES = {
    40: 1_648_073_088, 90: 2_367_266_688, 170: 3_517_976_448,
    357: P3_LAYER_BYTES[263168] * 36, 680: 8_061_828_480,
}


def budget_plan(window, reserve, *, p3_256k_bprime=None):
    if p3_256k_bprime is None:
        target = P3_LAYER_BYTES[window] * 36
        source = dict(kv_budget_source="Ulysses@37df00c P3 K24 P2048")
    else:
        if (window, reserve) != (263168, 1024):
            raise ValueError("P3 256K sweep requires a 263168-token window and 1024 suffix slots")
        target = P3_256K_BYTES[p3_256k_bprime]
        source = dict(kv_budget_source=f"p3_256k_b{p3_256k_bprime}", p3_256k_bprime=p3_256k_bprime)
    dense = 36 * 8 * 512 * window
    cache_plan = method.plan(window, target, 36, 8, 128, reserve)
    allocated = cache_plan["allocated_bytes"]
    if allocated > target:
        raise ValueError(f"{NAME} requires {allocated} bytes, exceeding the P3 budget of {target}")
    return dict(**source, kv_budget_bytes=target,
                dense_cache_bytes=dense, target_compression_factor=dense / target,
                projected_cache_bytes=allocated, cache_plan=cache_plan, suffix_reserve=reserve)
