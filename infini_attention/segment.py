"""Local causal attention and one read from the previous complete segments."""
import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right


def _rotate(x, cos, sin):
    # Preserve eager gradient accumulation order: multiply before slicing x.
    direct = x * cos[:, None]
    half = x.size(-1) // 2
    a, b = x[..., :half], x[..., half:]
    return direct + torch.cat((-b, a), dim=-1) * sin[:, None]


def attend(q, k, v, cos, sin, m, z, gate, *, segment, cached, dtype, fused):
    """K/V include any cached prefix. Passing cos=None means Q/K already have RoPE."""
    batch, heads, length, dim = q.shape
    groups, end = k.shape[1:3]
    offset = end - length
    if fused:
        from .triton_rope import project

        local_q, query = project(q, cos[:, offset:], sin[:, offset:])
        local_k, key = project(k, cos, sin, positive=end == segment)
    elif cos is not None:
        local_q = _rotate(q, cos[:, offset:], sin[:, offset:])
        local_k = _rotate(k, cos, sin)
    else:
        local_q, local_k = q, k

    # Keep SDPA's lower-right alignment for a partial segment after a cached prefix.
    mask = causal_lower_right(length, end) if offset and length > 1 else None
    local = F.scaled_dot_product_attention(
        local_q, local_k, v, attn_mask=mask, is_causal=offset == 0 and length > 1,
        enable_gqa=heads != groups)
    with torch.autocast(device_type=q.device.type, enabled=False):
        if fused:
            from .triton_memory import read
            out = read(query, m, z, local, gate)
        else:
            features = (F.elu(q.float()) + 1).reshape(batch, groups, -1, dim)
            memory = ((features @ m) / (features @ z).clamp_min(1e-8)).reshape_as(q)

        # No query in this segment can see the write. Never mutate training states.
        if end == segment:
            if not fused:
                key = F.elu(k.float()) + 1
            update = key.transpose(-1, -2) @ v.float()
            norm = key.sum(dim=-2).unsqueeze(-1)
            if cached and not torch.is_grad_enabled():
                m.add_(update)
                z.add_(norm)
            else:
                m, z = m + update, z + norm
    if not fused:
        weight = (gate.float() - 2.0).sigmoid()[None, :, None, None]
        out = torch.lerp(local.float(), memory, weight).to(dtype)
    return out, m, z
