"""Native V4 cache shapes and Ulysses limits for one BF16 sequence."""

import torch

from .attention import Cache, Geometry, LAYOUT
from ._vendor.niahlogkv.long_eval_plan import LENGTHS

ULYSSES = "ulysses-k48-p1024-hybrid"
# Distinct registered storage, excluding shared RoPE, from LogKV@4f39a5c1
# eval_ulysses_k12_checkpoint_k48_p1024_hybrid (B'=182). Keys include generation space.
ULYSSES_BYTES = {
    32768: 3_244_618_368,
    33792: 3_244_618_368,
    66560: 3_991_888_512,
    132096: 4_739_158_656,
    263168: 5_486_428_800,
    525312: 6_233_698_944,
    1049600: 6_233_698_944,
}


def cache_bytes(window):
    """Return native V4 and dense Qwen BF16 allocations at the same window."""
    g = Geometry()
    allocated = 0
    for ratio in LAYOUT:
        cache = Cache(g, ratio, window, 1, "meta", torch.bfloat16)
        allocated += sum(t.numel() * t.element_size() for t in cache.buffers())
    return allocated, len(LAYOUT) * window * 8 * 128 * 2 * 2


def cache_plan(window):
    allocated, dense = cache_bytes(window)
    target = ULYSSES_BYTES[window]
    if allocated > target:
        raise ValueError(f"V4 needs {allocated} B at window {window}, above the Ulysses limit {target} B")
    return dict(
        budget_source=ULYSSES, reference_logkv_bytes=target, target_cache_bytes=target,
        dense_reference_window_tokens=window, dense_persistent_cache_bytes=dense,
        persistent_cache_bytes=allocated, unused_reference_bytes=target - allocated,
        reference_kv_byte_compression_factor=dense / target, kv_byte_compression_factor=dense / allocated,
        kv_byte_retention_ratio=allocated / dense, kv_byte_saving_ratio=1 - allocated / dense,
    )


def budget(tokens):
    allocated, dense = cache_bytes(tokens + 1024)
    slots = len(LAYOUT) * min(tokens, Geometry().window) + sum(tokens // r for r in LAYOUT if r)
    return len(LAYOUT) * tokens / slots, allocated, dense / allocated


if __name__ == "__main__":
    print("length\tlogical_factor\tallocated_cache_bytes\tqwen_dense_byte_factor\tulysses_limit_bytes")
    for name, length in LENGTHS.items():
        ratio, size, byte_factor = budget(length)
        print(f"{name}\t{ratio:.3f}\t{size}\t{byte_factor:.3f}\t{ULYSSES_BYTES[length + 1024]}")
