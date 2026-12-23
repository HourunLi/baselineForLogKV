"""SM80 H2O inference. Both GEMMs stay in PyTorch, the FP32 probabilities stay on chip."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _scaled(x, scale: tl.constexpr):
    # Match BF16 matmul followed by a separate BF16 division before FP32 softmax.
    return (x.to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _row_stats(X, Stats, rows, length, offset, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    visible = offset + i % rows + 1
    maximum = -float("inf")
    denominator = 0.0
    for start in range(0, visible, BLOCK):
        col = start + tl.arange(0, BLOCK)
        x = tl.load(X + i.to(tl.int64) * length + col, col < visible, -float("inf"))
        logits = _scaled(x, SCALE)
        new_max = tl.maximum(maximum, tl.max(logits, 0))
        denominator = denominator * tl.exp(maximum - new_max) + tl.sum(tl.exp(logits - new_max), 0)
        maximum = new_max
    tl.store(Stats + 2 * i, maximum)
    tl.store(Stats + 2 * i + 1, 1.0 / denominator)


@triton.jit
def _probabilities_and_mass(X, Stats, Mass, rows, length, offset,
                            SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    head = tl.program_id(2)
    row = tl.program_id(1) * M + tl.arange(0, M)
    col = tl.program_id(0) * N + tl.arange(0, N)
    i = head * rows + row
    maximum = tl.load(Stats + 2 * i, row < rows, 0.0)
    inv = tl.load(Stats + 2 * i + 1, row < rows, 0.0)
    x = X + i[:, None].to(tl.int64) * length + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < length)
    raw = tl.load(x, valid & (col[None, :] <= offset + row[:, None]), -float("inf"))
    p = tl.exp(_scaled(raw, SCALE) - maximum[:, None]) * inv[:, None]
    tl.store(x, p.to(tl.bfloat16), valid)
    # Private column sums avoid races and nondeterministic atomic updates.
    block = head * tl.num_programs(1) + tl.program_id(1)
    tl.store(Mass + block.to(tl.int64) * length + col, tl.sum(p, 0), col < length)


def normalize_and_sum(scores: torch.Tensor, offset: int) -> torch.Tensor:
    """Overwrite contiguous [heads, rows, keys] BF16 scores with P, return FP32 sums over rows."""
    heads, rows, length = scores.shape
    scale = 1 / math.sqrt(128)
    stats = scores.new_empty((heads * rows, 2), dtype=torch.float32)
    block = 1024 if length <= 1024 else 4096
    _row_stats[heads * rows,](scores, stats, rows, length, offset, scale, block)
    m, n = (1, 1024) if rows == 1 else (32, 128)
    parts = triton.cdiv(rows, m)
    mass = scores.new_empty((heads, parts, length), dtype=torch.float32)
    _probabilities_and_mass[triton.cdiv(length, n), parts, heads](
        scores, stats, mass, rows, length, offset, scale, m, n
    )
    return mass[:, 0] if parts == 1 else mass.sum(1)


def probe(device: torch.device) -> None:
    """Exercise masked prefill, multi-tile normalization and decode without consuming model RNG."""
    generator = torch.Generator(device=device).manual_seed(41)
    for rows, length, offset in ((35, 145, 0), (256, 4353, 4000), (1, 4353, 4352)):
        raw = torch.randn((2, rows, length), device=device, generator=generator).mul_(12).bfloat16()
        future = torch.ones(rows, length, device=device, dtype=torch.bool).triu_(offset + 1)
        reference = (raw / math.sqrt(128)).masked_fill_(future, -torch.inf).softmax(-1, dtype=torch.float32)
        mass = normalize_and_sum(raw, offset)
        torch.testing.assert_close(mass, reference.sum(1), rtol=2e-5, atol=1e-7)
        torch.testing.assert_close(raw, reference.bfloat16(), rtol=0.008, atol=0)
