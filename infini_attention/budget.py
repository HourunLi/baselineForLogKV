"""One Qwen3-8B sequence, all layers, BF16 local KV and FP32 Infini state."""

ULYSSES = "ulysses-k48-p1024-hybrid"
# Unique registered cache storage, excluding shared RoPE, LogKV@4f39a5c1, B'=182.
# Only the long passes include the extra 1024 generation positions.
ULYSSES_BYTES = {
    32768: 3_244_618_368,
    33792: 3_244_618_368,
    66560: 3_991_888_512,
    132096: 4_739_158_656,
    263168: 5_486_428_800,
    525312: 6_233_698_944,
    1049600: 6_233_698_944,
}
TRAINED_SEGMENT = 2048
KV_PER_TOKEN = 36 * 8 * 128 * 2 * 2
MEMORY_BYTES = 36 * 8 * (128 * 128 + 128) * 4  # M and z


def ulysses_budget(window):
    if window not in ULYSSES_BYTES:
        raise ValueError(f"no Ulysses reference for window {window}")
    target = ULYSSES_BYTES[window]
    segment, unused = divmod(target - MEMORY_BYTES, KV_PER_TOKEN)
    allocated = target - unused
    dense = window * KV_PER_TOKEN
    return dict(
        budget_source=ULYSSES, reference_logkv_bytes=target, target_cache_bytes=target,
        trained_segment_length=TRAINED_SEGMENT, segment_length=segment,
        dense_reference_window_tokens=window, dense_persistent_cache_bytes=dense,
        persistent_cache_bytes=allocated, unused_reference_bytes=unused,
        local_kv_bytes=segment * KV_PER_TOKEN, memory_bytes=MEMORY_BYTES,
        reference_kv_byte_compression_factor=dense / target, kv_byte_compression_factor=dense / allocated,
        kv_byte_retention_ratio=allocated / dense, kv_byte_saving_ratio=1 - allocated / dense,
    )
