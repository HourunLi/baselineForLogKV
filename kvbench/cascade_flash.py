"""Use FlashAttention's row log normalizers to accumulate exact causal EMA scores."""
import torch
import triton
import triton.language as tl


@triton.jit
def _columns(Q, K, LSE, Decay, Mass, count, length, qh, qt, kh, kt,
             REPEAT: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
             M: tl.constexpr, N: tl.constexpr):
    head = tl.program_id(1)
    col = tl.program_id(0) * N + tl.arange(0, N)
    channel = tl.arange(0, D)
    k = tl.load(K + (head // REPEAT) * kh + col[:, None] * kt + channel[None, :],
                col[:, None] < length, 0.)
    acc = tl.zeros((N,), tl.float32)
    # FlashAttention aligns the *last* query with the last key.
    past = length - count
    first = tl.maximum(tl.program_id(0) * N - past, 0)
    for start in range(first, count, M):
        row = start + tl.arange(0, M)
        q = tl.load(Q + head * qh + row[:, None] * qt + channel[None, :], row[:, None] < count, 0.)
        lse = tl.load(LSE + head * count + row, row < count, 0.)
        w = tl.load(Decay + row, row < count, 0.)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        p = tl.exp(tl.where(row[:, None] + past >= col[None, :], logits - lse[:, None], -float("inf")))
        acc += tl.sum(p * w[:, None], axis=0)
    tl.store(Mass + head * length + col, acc, col < length)


def column_mass(q, k, lse, decay):
    _, heads, count, dim = q.shape
    groups, length = k.shape[1:3]
    mass = q.new_empty(1, heads, length, dtype=torch.float32)
    _columns[triton.cdiv(length, 64), heads](
        q, k, lse.contiguous(), decay, mass, count, length, *q.stride()[1:3], *k.stride()[1:3],
        heads // groups, dim, dim ** -0.5, 64, 64,
    )
    return mass


def flash_attention(q, k, v, decay):
    from flash_attn import flash_attn_func

    # flash-attn 2.8.3 returns LSE without allocating dropout scores when dropout_p == 0.
    output, lse, _ = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                    dropout_p=0.0, causal=True, return_attn_probs=True)
    return output.transpose(1, 2), column_mass(q, k, lse, decay)
