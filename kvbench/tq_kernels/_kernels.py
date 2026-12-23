# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for this project: vLLM v0.24.0, 4-bit MSE/NC only. See SOURCE.md.
"""Single-layer TurboQuant kernels, with paged 134-byte slots for Qwen3-8B."""

from typing import Any

import torch
import triton
import triton.language as tl

from ._stage2 import _fwd_kernel_stage2


_TILE = 16384


def _check_cache(cache, dim, mse_bits, key_packed_size, value_quant_bits, key_fp8):
    if (dim, mse_bits, key_packed_size, value_quant_bits, key_fp8) != (128, 4, 66, 4, False):
        raise ValueError("Expected 128-dimensional TurboQuant 4-bit keys and values")
    if (cache.ndim != 4 or cache.shape[1] != 16 or cache.shape[3] != 134
            or cache.dtype != torch.uint8 or not cache.is_contiguous()):
        raise ValueError("Expected contiguous uint8 cache [pages, 16, Hk, 134]")


@triton.jit
def _store_quantized_value(
    Value_ptr,
    KV_cache_ptr,
    base,  # pid * D offset into Value_ptr
    slot_base,  # byte offset into KV_cache_ptr for this slot+head
    d_offs,  # tl.arange(0, BLOCK_D)
    d_mask,  # d_offs < D
    D: tl.constexpr,
    KPS: tl.constexpr,
    VAL_DATA_BYTES: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Uniform quantization of values to 4 bits, pack, and store with scale/zero."""
    val_cache_offset = KPS

    val_vec = tl.load(Value_ptr + base + d_offs, mask=d_mask, other=0.0).to(
        tl.float32
    )
    val_min = tl.min(tl.where(d_mask, val_vec, float("inf")), axis=0)
    val_max = tl.max(tl.where(d_mask, val_vec, -float("inf")), axis=0)
    v_scale = (val_max - val_min) / 15.0
    v_scale = tl.where(v_scale > 1e-8, v_scale, 1e-8)

    # Quantize all D elements from register (no re-load)
    q_all = tl.minimum(
        tl.maximum(((val_vec - val_min) / v_scale + 0.5).to(tl.int32), 0), 15
    )
    # Reshape to pairs and pack two 4-bit values per byte
    q_pairs = tl.reshape(q_all, [BLOCK_D // 2, 2])
    shifts_4 = tl.arange(0, 2) * 4
    packed_val = tl.sum((q_pairs & 0xF) << shifts_4[None, :], axis=1).to(tl.uint8)
    val_offs = tl.arange(0, BLOCK_D // 2)
    val_mask = val_offs < VAL_DATA_BYTES
    tl.store(
        KV_cache_ptr + slot_base + val_cache_offset + val_offs,
        packed_val,
        mask=val_mask,
    )

    sc_offset = val_cache_offset + VAL_DATA_BYTES
    sc_f16 = v_scale.to(tl.float16)
    sc_u16 = sc_f16.to(tl.uint16, bitcast=True)
    tl.store(KV_cache_ptr + slot_base + sc_offset, (sc_u16 & 0xFF).to(tl.uint8))
    tl.store(
        KV_cache_ptr + slot_base + sc_offset + 1,
        ((sc_u16 >> 8) & 0xFF).to(tl.uint8),
    )
    zr_f16 = val_min.to(tl.float16)
    zr_u16 = zr_f16.to(tl.uint16, bitcast=True)
    tl.store(KV_cache_ptr + slot_base + sc_offset + 2, (zr_u16 & 0xFF).to(tl.uint8))
    tl.store(
        KV_cache_ptr + slot_base + sc_offset + 3,
        ((zr_u16 >> 8) & 0xFF).to(tl.uint8),
    )


@triton.jit
def _tq_fused_store_mse(
    # Post-rotation inputs
    Y_ptr,  # [NH, D] float32 — rotated normalized keys (x_hat @ PiT)
    Norms_ptr,  # [NH] float32 — key vector norms (||k||)
    Value_ptr,  # [NH, D] float32 — raw values
    # Quantization tables
    Midpoints_ptr,  # [n_centroids-1] float32
    # Cache and indexing
    KV_cache_ptr,  # [total_bytes] uint8 (flattened view)
    Slot_mapping_ptr,  # [N] int32 — per-token slot indices
    # Cache strides
    stride_cache_block: tl.constexpr,
    stride_cache_pos: tl.constexpr,
    stride_cache_head: tl.constexpr,
    # Dimensions
    D: tl.constexpr,
    H: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    # TQ layout
    MSE_BYTES: tl.constexpr,
    KPS: tl.constexpr,
    # Value quantization
    VAL_DATA_BYTES: tl.constexpr,
    # MSE params
    MSE_BITS: tl.constexpr,
    N_CENTROIDS: tl.constexpr,
):
    """Fused MSE quantize + pack + store.

    Performs binary-search bucketize, MSE index packing, norm storage,
    and value quantization in one kernel.
    """
    pid = tl.program_id(0)
    token_idx = pid // H
    head_idx = pid % H

    slot = tl.load(Slot_mapping_ptr + token_idx)
    if slot < 0:
        return
    blk = (slot // BLOCK_SIZE).to(tl.int64)
    off = (slot % BLOCK_SIZE).to(tl.int64)
    head_idx_i64 = tl.cast(head_idx, tl.int64)
    slot_base = (
        blk * stride_cache_block
        + off * stride_cache_pos
        + head_idx_i64 * stride_cache_head
    )

    base = pid * D
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    # ── 1. BINARY SEARCH BUCKETIZE ───────────────────────────────────
    # Midpoints are sorted (N_CENTROIDS-1 values); binary search finds
    # insertion point in MSE_BITS iterations vs N_CENTROIDS-1 for linear.
    y_vec = tl.load(Y_ptr + base + d_offs, mask=d_mask, other=0.0)
    lo = tl.zeros([BLOCK_D], dtype=tl.int32)
    hi = tl.full([BLOCK_D], N_CENTROIDS - 1, dtype=tl.int32)
    for _ in range(MSE_BITS):
        mid = (lo + hi) >> 1
        # Clamp to valid midpoint index [0, N_CENTROIDS-2] for load safety;
        # the search result (lo) is still correct since converged lanes
        # don't change.
        safe_mid = tl.minimum(mid, N_CENTROIDS - 2)
        mid_val = tl.load(Midpoints_ptr + safe_mid, mask=d_mask, other=0.0)
        lo = tl.where(y_vec >= mid_val, mid + 1, lo)
        hi = tl.where(y_vec >= mid_val, hi, mid)
    idx = tl.minimum(lo, N_CENTROIDS - 1)

    # ── 2. PACK MSE INDICES from register idx ─────────────────────────
    idx_pairs = tl.reshape(idx, [BLOCK_D // 2, 2])
    shifts_4 = tl.arange(0, 2) * 4
    packed = tl.sum((idx_pairs & 0xF) << shifts_4[None, :], axis=1).to(tl.uint8)
    mse_offs = tl.arange(0, BLOCK_D // 2)
    mse_mask = mse_offs < MSE_BYTES
    tl.store(KV_cache_ptr + slot_base + mse_offs, packed, mask=mse_mask)

    # ── 3. STORE vec_norm (fp16, 2 bytes) ─────────────────────────────
    norm_offset = MSE_BYTES

    vn_f16 = tl.load(Norms_ptr + pid).to(tl.float16)
    vn_u16 = vn_f16.to(tl.uint16, bitcast=True)
    tl.store(KV_cache_ptr + slot_base + norm_offset, (vn_u16 & 0xFF).to(tl.uint8))
    tl.store(
        KV_cache_ptr + slot_base + norm_offset + 1, ((vn_u16 >> 8) & 0xFF).to(tl.uint8)
    )

    # ── 4. VALUE QUANTIZE + PACK ──────────────────────────────────────
    _store_quantized_value(
        Value_ptr,
        KV_cache_ptr,
        base,
        slot_base,
        d_offs,
        d_mask,
        D=D,
        KPS=KPS,
        VAL_DATA_BYTES=VAL_DATA_BYTES,
        BLOCK_D=BLOCK_D,
    )


def triton_turboquant_store(
    key: torch.Tensor,  # [N, H, D] — raw keys (post-RoPE)
    value: torch.Tensor,  # [N, H, D] — raw values
    kv_cache: torch.Tensor,  # [num_blocks, block_size, Hk, padded_slot] uint8
    slot_mapping: torch.Tensor,  # [N] int32
    PiT: torch.Tensor,  # [D, D] float32
    midpoints: torch.Tensor,  # [n_centroids-1] float32
    mse_bits: int,
    key_packed_size: int,
    value_quant_bits: int,
    key_fp8: bool = False,
):
    """Normalize, rotate, bucketize and pack a batch of post-RoPE keys and values."""
    N, H, D = key.shape
    _check_cache(kv_cache, D, mse_bits, key_packed_size, value_quant_bits, key_fp8)
    if value.shape != key.shape or H != kv_cache.size(2) or slot_mapping.numel() != N:
        raise ValueError("Incompatible key/value, KV heads or slot mapping")
    if midpoints.numel() != 15:
        raise ValueError("Expected 15 centroid midpoints")
    # Limit rotation and normalization workspace even for a million-token prompt.
    slots = slot_mapping.reshape(-1).contiguous()
    for start in range(0, N, _TILE):
        span = slice(start, start + _TILE)
        k_flat = key[span].float().reshape(-1, D)
        norms = k_flat.norm(dim=1, keepdim=True)
        y = (k_flat / (norms + 1e-8)) @ PiT
        v_flat = value[span].float().reshape(-1, D).contiguous()
        _tq_fused_store_mse[(y.size(0),)](
            y, norms.squeeze(1), v_flat, midpoints.contiguous(), kv_cache.view(-1), slots[span],
            stride_cache_block=kv_cache.stride(0),
            stride_cache_pos=kv_cache.stride(1),
            stride_cache_head=kv_cache.stride(2),
            D=D, H=H, BLOCK_SIZE=16, BLOCK_D=D,
            MSE_BYTES=64, KPS=key_packed_size, VAL_DATA_BYTES=64,
            MSE_BITS=mse_bits, N_CENTROIDS=16, num_warps=4, num_stages=1,
        )


@triton.jit
def _tq_decode_stage1(
    # Precomputed query projection
    Q_rot_ptr,  # [B, Hq, D] float32
    # Compressed KV cache (combined K+V)
    KV_cache_ptr,  # [num_blocks, block_size, Hk, padded_slot] uint8
    # Block table and sequence info
    Block_table_ptr,  # [B, max_num_blocks] int32
    Seq_lens_ptr,  # [B] int32
    # TQ parameters
    Centroids_ptr,  # [n_centroids] float32
    # Output (intermediate for stage2)
    Mid_o_ptr,  # [B, Hq, NUM_KV_SPLITS, D+1] float32
    # Strides
    stride_qb,
    stride_qh,  # Q strides: [B, Hq, D]
    stride_cache_block,
    stride_cache_pos,
    stride_cache_head,  # KV cache
    stride_bt_b,  # block_table stride per batch
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,  # mid_o strides
    # Constexpr dims
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # KV cache block_size (pages)
    NUM_KV_SPLITS: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,  # Hq // Hk
    # TQ layout constants
    MSE_BITS: tl.constexpr,
    MSE_BYTES: tl.constexpr,  # ceil(D * mse_bits / 8)
    KPS: tl.constexpr,  # key_packed_size
    VAL_DATA_BYTES: tl.constexpr,
    # Score constants
    ATTN_SCALE: tl.constexpr,  # 1/sqrt(D)
    # Block tile sizes
    BLOCK_D: tl.constexpr,  # next_power_of_2(HEAD_DIM)
    BLOCK_KV: tl.constexpr,  # tokens per tile (4)
    NORM_CORRECTION: tl.constexpr = 0,  # 1 = re-normalize centroids
):
    bid = tl.program_id(0)  # batch index
    hid = tl.program_id(1)  # q_head index
    sid = tl.program_id(2)  # kv_split index

    kv_head = hid // KV_GROUP_SIZE

    # Sequence length for this batch
    seq_len = tl.load(Seq_lens_ptr + bid)

    # KV split range
    split_len = tl.cdiv(seq_len, NUM_KV_SPLITS)
    split_start = split_len * sid
    split_end = tl.minimum(split_start + split_len, seq_len)

    if split_start >= split_end:
        return

    # Dimension offsets
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    kv_range = tl.arange(0, BLOCK_KV)

    # Load query vector: q_rot — [BLOCK_D] float32
    q_base = bid * stride_qb + hid * stride_qh
    q_rot = tl.load(Q_rot_ptr + q_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    # Precompute byte/bit index vectors for MSE gather loads
    mse_bit_off = d_offs * MSE_BITS
    mse_byte_idx = mse_bit_off // 8
    mse_bit_shift = mse_bit_off % 8
    mse_mask = (1 << MSE_BITS) - 1

    # Online softmax accumulators
    m_prev = -float("inf")
    l_prev = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    bt_base = bid * stride_bt_b

    # ================================================================
    # TILED LOOP: process BLOCK_KV tokens per iteration
    # ================================================================
    for start_n in range(split_start, split_end, BLOCK_KV):
        kv_offs = start_n + kv_range
        kv_mask = kv_offs < split_end

        page_idx = kv_offs // BLOCK_SIZE
        page_off = kv_offs % BLOCK_SIZE
        block_nums = tl.load(
            Block_table_ptr + bt_base + page_idx,
            mask=kv_mask,
            other=0,
        ).to(tl.int64)

        slot_bases = (
            block_nums * stride_cache_block
            + page_off.to(tl.int64) * stride_cache_pos
            + tl.cast(kv_head, tl.int64) * stride_cache_head
        )

        # ============================================================
        # COMPUTE ATTENTION SCORES: [BLOCK_KV]
        # ============================================================
        # MSE unpack + norms
        mse_addrs0 = slot_bases[:, None] + mse_byte_idx[None, :]
        mse_raw0 = tl.load(
            KV_cache_ptr + mse_addrs0,
            mask=kv_mask[:, None] & d_mask[None, :],
            other=0,
        ).to(tl.int32)
        mse_idx = (mse_raw0 >> mse_bit_shift[None, :]) & mse_mask

        # Centroid gather + dot product
        c_vals = tl.load(
            Centroids_ptr + mse_idx,
            mask=kv_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        # Norm correction: re-normalize centroid vector to unit norm
        if NORM_CORRECTION:
            c_norm_sq = tl.sum(
                tl.where(d_mask[None, :], c_vals * c_vals, 0.0),
                axis=1,
            )
            c_inv_norm = 1.0 / tl.sqrt(c_norm_sq + 1e-16)
            c_vals = c_vals * c_inv_norm[:, None]

        term1 = tl.sum(
            tl.where(d_mask[None, :], q_rot[None, :] * c_vals, 0.0),
            axis=1,
        )

        # Load norms (fp16 -> fp32): norms are at MSE_BYTES offset
        norm_bases = slot_bases + MSE_BYTES
        n_lo = tl.load(KV_cache_ptr + norm_bases, mask=kv_mask, other=0).to(
            tl.uint16
        )
        n_hi = tl.load(KV_cache_ptr + norm_bases + 1, mask=kv_mask, other=0).to(
            tl.uint16
        )
        vec_norms = (n_lo | (n_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        scores = vec_norms * term1 * ATTN_SCALE
        scores = tl.where(kv_mask, scores, -float("inf"))

        # ============================================================
        # ONLINE SOFTMAX UPDATE (block-level)
        # ============================================================
        n_e_max = tl.maximum(tl.max(scores, 0), m_prev)
        re_scale = tl.exp(m_prev - n_e_max)
        p = tl.exp(scores - n_e_max)

        # ============================================================
        # VALUE LOAD + DEQUANTIZE: [BLOCK_KV, BLOCK_D]
        # ============================================================
        val_bases = slot_bases + KPS

        vb_idx = d_offs // 2
        vb_shift = (d_offs % 2) * 4
        val_addrs = val_bases[:, None] + vb_idx[None, :]
        val_raw = tl.load(
            KV_cache_ptr + val_addrs,
            mask=kv_mask[:, None] & d_mask[None, :],
            other=0,
        ).to(tl.int32)
        v_idx = ((val_raw >> vb_shift[None, :]) & 0xF).to(tl.float32)

        sc_bases = val_bases + VAL_DATA_BYTES
        sc_lo = tl.load(KV_cache_ptr + sc_bases, mask=kv_mask, other=0).to(
            tl.uint16
        )
        sc_hi = tl.load(KV_cache_ptr + sc_bases + 1, mask=kv_mask, other=0).to(
            tl.uint16
        )
        v_scales = (
            (sc_lo | (sc_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        )
        zr_lo = tl.load(KV_cache_ptr + sc_bases + 2, mask=kv_mask, other=0).to(
            tl.uint16
        )
        zr_hi = tl.load(KV_cache_ptr + sc_bases + 3, mask=kv_mask, other=0).to(
            tl.uint16
        )
        v_zeros = (zr_lo | (zr_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        values = v_idx * v_scales[:, None] + v_zeros[:, None]

        # ============================================================
        # WEIGHTED VALUE ACCUMULATION
        # ============================================================
        acc = acc * re_scale + tl.sum(p[:, None] * values, 0)
        l_prev = l_prev * re_scale + tl.sum(p, 0)
        m_prev = n_e_max

    # Store partial result
    out_base = bid * stride_mid_b + hid * stride_mid_h + sid * stride_mid_s
    safe_l = tl.where(l_prev > 0.0, l_prev, 1.0)
    tl.store(Mid_o_ptr + out_base + d_offs, acc / safe_l, mask=d_mask)
    lse = m_prev + tl.log(safe_l)
    tl.store(Mid_o_ptr + out_base + HEAD_DIM, lse)


# ---------------------------------------------------------------------------
# Pre-dequant kernel: Bulk dequant K (MSE+norms) and V to fp16
# ---------------------------------------------------------------------------


@triton.jit
def _tq_full_dequant_kv(
    KV_cache_ptr,
    Block_table_ptr,
    Centroids_ptr,
    K_out_ptr,  # [B, Hk, max_seq, D] float16
    V_out_ptr,  # [B, Hk, max_seq, D] float16
    stride_ko_b,
    stride_ko_h,
    stride_ko_s,
    stride_vo_b,
    stride_vo_h,
    stride_vo_s,
    stride_cache_block,
    stride_cache_pos,
    stride_cache_head,
    stride_bt_b,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    MSE_BYTES: tl.constexpr,
    KPS: tl.constexpr,
    VAL_DATA_BYTES: tl.constexpr,
    MSE_BITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NORM_CORRECTION: tl.constexpr = 0,
):
    """Full dequant: reconstruct K (MSE centroids * norm) and V to fp16."""
    pos = tl.program_id(0)
    bh = tl.program_id(1)
    bid = bh // NUM_KV_HEADS
    hid = bh % NUM_KV_HEADS

    page_idx = pos // BLOCK_SIZE
    page_off = pos % BLOCK_SIZE
    block_num = tl.load(Block_table_ptr + bid * stride_bt_b + page_idx).to(tl.int64)
    slot_base = (
        block_num * stride_cache_block
        + tl.cast(page_off, tl.int64) * stride_cache_pos
        + tl.cast(hid, tl.int64) * stride_cache_head
    )

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM

    # === K dequant ===
    ko_base = bid * stride_ko_b + hid * stride_ko_h + pos * stride_ko_s
    mse_bit_off = d_offs * MSE_BITS
    mse_byte_idx = mse_bit_off // 8
    mse_bit_shift = mse_bit_off % 8
    mse_umask = (1 << MSE_BITS) - 1

    mse_raw0 = tl.load(
        KV_cache_ptr + slot_base + mse_byte_idx, mask=d_mask, other=0
    ).to(tl.int32)
    mse_idx = (mse_raw0 >> mse_bit_shift) & mse_umask

    k_mse = tl.load(Centroids_ptr + mse_idx, mask=d_mask, other=0.0)

    # Norm correction: re-normalize centroid vector to unit norm
    if NORM_CORRECTION:
        c_norm_sq = tl.sum(tl.where(d_mask, k_mse * k_mse, 0.0), axis=0)
        c_inv_norm = 1.0 / tl.sqrt(c_norm_sq + 1e-16)
        k_mse = k_mse * c_inv_norm

    # Norms at MSE_BYTES offset (no QJL bytes)
    norm_base = slot_base + MSE_BYTES
    n_lo = tl.load(KV_cache_ptr + norm_base).to(tl.uint16)
    n_hi = tl.load(KV_cache_ptr + norm_base + 1).to(tl.uint16)
    vec_norm = (n_lo | (n_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)

    k_recon = vec_norm * k_mse
    tl.store(K_out_ptr + ko_base + d_offs, k_recon.to(tl.float16), mask=d_mask)

    # === V dequant ===
    val_base = slot_base + KPS
    vb_idx = d_offs // 2
    vb_shift = (d_offs % 2) * 4
    val_raw = tl.load(KV_cache_ptr + val_base + vb_idx, mask=d_mask, other=0).to(
        tl.int32
    )
    v_idx = ((val_raw >> vb_shift) & 0xF).to(tl.float32)

    sc_base = val_base + VAL_DATA_BYTES
    sc_lo = tl.load(KV_cache_ptr + sc_base).to(tl.uint16)
    sc_hi = tl.load(KV_cache_ptr + sc_base + 1).to(tl.uint16)
    v_scale = (sc_lo | (sc_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    zr_lo = tl.load(KV_cache_ptr + sc_base + 2).to(tl.uint16)
    zr_hi = tl.load(KV_cache_ptr + sc_base + 3).to(tl.uint16)
    v_zero = (zr_lo | (zr_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    v_vals = v_idx * v_scale + v_zero

    vo_base = bid * stride_vo_b + hid * stride_vo_h + pos * stride_vo_s
    tl.store(V_out_ptr + vo_base + d_offs, v_vals.to(tl.float16), mask=d_mask)


def triton_turboquant_decode_attention(
    query: torch.Tensor,  # [B, Hq, D] — original query
    kv_cache: torch.Tensor,  # [num_blocks, block_size, Hk, padded_slot] uint8
    block_table: torch.Tensor,  # [B, max_num_blocks] int32
    seq_lens: torch.Tensor,  # [B] int32
    Pi: torch.Tensor,  # [D, D] float32
    centroids: torch.Tensor,  # [n_centroids] float32
    scale: float,
    mse_bits: int,
    key_packed_size: int,
    value_quant_bits: int,
    key_fp8: bool = False,
    norm_correction: bool = False,
    PiT: torch.Tensor | None = None,  # [D, D] pre-computed Pi.T contiguous
    # Pre-allocated buffers (optional, avoids per-call allocation)
    mid_o_buf: torch.Tensor | None = None,
    output_buf: torch.Tensor | None = None,
    lse_buf: torch.Tensor | None = None,
    buf_holder: Any = None,
    max_num_kv_splits: int = 32,  # fixed split count (must be constant for cudagraph)
) -> torch.Tensor:
    """Launch fused TQ decode attention (Triton stage1 + stage2).

    Returns: output tensor [B, Hq, D] in query's dtype.
    """
    B, Hq, D = query.shape
    Hk = kv_cache.shape[2]
    block_size = kv_cache.shape[1]
    kv_group_size = Hq // Hk
    device = query.device

    _check_cache(kv_cache, D, mse_bits, key_packed_size, value_quant_bits, key_fp8)
    if Hq % Hk or centroids.numel() != 16 or seq_lens.numel() != B:
        raise ValueError("Incompatible GQA, centroid table or sequence lengths")
    if block_table.ndim != 2 or block_table.size(0) != B or block_table.stride(1) != 1:
        raise ValueError("Expected block_table [batch, pages] with unit page stride")
    centroids = centroids.contiguous()
    seq_lens = seq_lens.contiguous()
    # Compute q_rot = q @ Pi.T (rotated query for MSE key scoring)
    q_float = query.float()
    if PiT is None:
        PiT = Pi.T.contiguous()
    q_rot = (q_float @ PiT).contiguous()

    NUM_KV_SPLITS = max_num_kv_splits

    if (
        mid_o_buf is not None
        and mid_o_buf.shape[0] >= B
        and mid_o_buf.shape[2] >= NUM_KV_SPLITS
    ):
        mid_o = mid_o_buf[:B, :Hq, :NUM_KV_SPLITS, :]
    else:
        mid_o = torch.empty(
            B,
            Hq,
            NUM_KV_SPLITS,
            D + 1,
            dtype=torch.float32,
            device=device,
        )
        if buf_holder is not None:
            buf_holder._tq_mid_o_buf = mid_o

    # Stage 1: split-KV tiled attention scoring + value accumulation
    BLOCK_KV = 4
    grid = (B, Hq, NUM_KV_SPLITS)
    _tq_decode_stage1[grid](
        q_rot,
        kv_cache,
        block_table,
        seq_lens,
        centroids,
        mid_o,
        q_rot.stride(0),
        q_rot.stride(1),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        block_table.stride(0),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        NUM_KV_HEADS=Hk,
        HEAD_DIM=D,
        BLOCK_SIZE=block_size,
        NUM_KV_SPLITS=NUM_KV_SPLITS,
        KV_GROUP_SIZE=kv_group_size,
        MSE_BITS=mse_bits,
        MSE_BYTES=64,
        KPS=key_packed_size,
        VAL_DATA_BYTES=64,
        ATTN_SCALE=scale,
        BLOCK_D=D,
        BLOCK_KV=BLOCK_KV,
        NORM_CORRECTION=1 if norm_correction else 0,
        num_warps=1,
        num_stages=1,
    )

    # Stage 2: Reduce across KV splits
    # Output in query dtype — eliminates float16_copy kernel after stage2
    out_dtype = query.dtype
    if (
        output_buf is not None
        and output_buf.shape[0] >= B
        and output_buf.dtype == out_dtype
    ):
        output = output_buf[:B, :Hq, :D]
    else:
        output = torch.empty(B, Hq, D, dtype=out_dtype, device=device)
        if buf_holder is not None:
            buf_holder._tq_output_buf = output
    if lse_buf is not None and lse_buf.shape[0] >= B:
        lse = lse_buf[:B, :Hq]
    else:
        lse = torch.empty(B, Hq, dtype=torch.float32, device=device)
        if buf_holder is not None:
            buf_holder._tq_lse_buf = lse

    grid2 = (B, Hq)
    _fwd_kernel_stage2[grid2](
        mid_o,
        output,
        lse,
        seq_lens,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        output.stride(0),
        output.stride(1),
        lse.stride(0),
        NUM_KV_SPLITS=NUM_KV_SPLITS,
        BLOCK_DV=D,
        Lv=D,
        OUTPUT_FP16=1 if out_dtype == torch.float16 else 0,
        num_warps=4,
        num_stages=2,
    )

    return output  # already in query dtype


def unpack(cache, length: int, Pi, centroids, *, tail=0, pages=None):
    """Dequantize the prefix directly into the final K/V pair. Caller fills the suffix."""
    _check_cache(cache, Pi.size(-1), 4, 66, 4, False)
    if min(length, tail) < 0 or length + tail > cache.size(0) * 16 or centroids.numel() != 16:
        raise ValueError("Invalid cache prefix or centroid table")
    heads = cache.size(2)
    k = torch.empty((1, heads, length + tail, 128), device=cache.device, dtype=torch.bfloat16)
    v = torch.empty_like(k)
    if pages is None:
        pages = torch.arange((length + 15) // 16, device=cache.device, dtype=torch.int32)
    elif pages.numel() * 16 < length or pages.ndim != 1 or not pages.is_contiguous():
        raise ValueError("Insufficient or non-contiguous block table")
    rotation = Pi.half()
    # Reuse bounded FP16 scratch, not an extra pair of full-sequence tensors.
    tile = min(length, _TILE)
    keys = torch.empty((1, heads, tile, 128), device=cache.device, dtype=torch.float16)
    values = torch.empty_like(keys)
    for start in range(0, length, _TILE):
        n = min(length - start, _TILE)
        _tq_full_dequant_kv[(n, heads)](
            cache, pages[start // 16:], centroids.contiguous(), keys, values,
            *keys.stride()[:3], *values.stride()[:3], *cache.stride()[:3], pages.numel(),
            HEAD_DIM=128, BLOCK_SIZE=16, NUM_KV_HEADS=heads, MSE_BYTES=64,
            KPS=66, VAL_DATA_BYTES=64, MSE_BITS=4, BLOCK_D=128, NORM_CORRECTION=1,
            num_warps=4,
        )
        k[:, :, start:start+n].copy_(keys[:, :, :n] @ rotation)
        v[:, :, start:start+n].copy_(values[:, :, :n])
    return k, v
