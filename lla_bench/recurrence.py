"""Base-two weak HAttention with a scalar decay (upstream HStruct.MAMBA2).

A prefix of length p has one completed, gated K^T V sum for each set bit of
p. At the next query, bit j is read with lambda[j+1], and the new token with
lambda[0]. Carry immediately after the read, equivalent to cascading before
the next insert in HanGuo97/log-linear-attention's HState.cascade_weak.
"""
import torch
from torch import nn


class MatrixCache(nn.Module):
    def __init__(self, batch, groups, key_dim, value_dim, window, device):
        super().__init__()
        self.window = window
        self.count = 0
        self.register_buffer("states", torch.empty(
            window.bit_length(), batch, groups, key_dim, value_dim,
            device=device, dtype=torch.float32), persistent=False)

    def reset(self):
        # Occupancy is completely determined by count. Each new live slot is overwritten.
        self.count = 0


def _tile_heads(tensor, heads):
    """Broadcast shared projections only for the current tile."""
    groups = tensor.size(1)
    if groups == heads:
        return tensor
    if groups == 1:
        return tensor.expand(-1, heads, -1, -1)
    return tensor.repeat_interleave(heads // groups, dim=1)


def weak_attention(q, k, v, log_decay, weights, cache=None, tile=128, *, split_training=False):
    """q/k [B,Q/KG,T,K], v [B,G,T,V], log_decay [B,G,T], positive weights [B,H,T,L].

    FP32 states and sums. Tiles are aligned powers of two so outside prefix
    blocks stay at the same read level throughout a tile. Pairwise operations
    batch up to four cached tiles or sixteen aligned V2 training tiles.
    """
    query_heads, length = q.shape[1:3]
    heads, groups = weights.size(1), v.size(1)
    start = 0 if cache is None else cache.count
    end = start + length
    if (length < 1 or tile < 1 or heads % groups or heads % query_heads or groups % k.size(1)
            or weights.size(-1) < (end - 1).bit_length() + 1):
        raise ValueError("invalid sequence length, GQA shape, tile size or number of read levels")
    if cache is not None and end > cache.window:
        raise ValueError("recurrent cache window exceeded")
    if cache is not None and torch.is_grad_enabled():
        raise ValueError("a persistent inference cache requires no_grad")
    fused = False
    if (split_training and q.is_cuda and q.shape[0] == 1 and tile == 128 and query_heads == k.size(1) == 8
            and heads == groups == 32 and q.size(-1) == k.size(-1) == v.size(-1) == 128
            and q.dtype == k.dtype == torch.bfloat16
            and v.dtype == log_decay.dtype == weights.dtype == torch.float32):
        from .triton_runtime import enabled
        fused = enabled(q.device)
    return _run(q, k, v, log_decay, weights, cache, tile, split_training, fused)


def _run(q, k, v, log_decay, weights, cache, tile, split_training, fused):
    length = q.size(2)
    start = 0 if cache is None else cache.count
    if fused and cache is not None and length == 1:
        from .triton_decode import decode
        return decode(q, k, v, log_decay, weights, cache)
    live = {j: cache.states[j] for j in range(start.bit_length()) if start & (1 << j)}
    inputs = (q, k, v, weights, log_decay)
    tile_indices = {}
    if split_training and cache is None and torch.is_grad_enabled() and tile.bit_count() == 1 and length % tile == 0:
        # Split once so each gradient is concatenated just once. Group local
        # products, but keep the exact serial read/decay/merge order.
        outputs = []
        for parts in zip(*(x.split(16 * tile, dim=2) for x in inputs)):
            if length < 32768:
                y, live = _scan(parts, live, None, tile, tile_indices, training=True, fused=fused)
            else:
                y, levels, *states = _Replay.apply(tuple(live), tile, tile_indices, fused, *parts, *live.values())
                live = dict(zip(levels, states, strict=True))
            outputs.append(y)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
    return _scan(inputs, live, cache, tile, tile_indices, fused=fused)[0]


def _scan(inputs, live, cache, tile, tile_indices, training=False, fused=False):
    q, k, v, weights, _ = inputs
    batch, query_heads, length, key_dim = q.shape
    heads, groups, value_dim = weights.size(1), v.size(1), v.size(-1)
    start = 0 if cache is None else cache.count
    end = start + length
    outputs = []
    pos = start
    while pos < end:
        limit = min(tile, end - pos, (pos & -pos) if pos else end)
        j = limit.bit_length() - 1
        width = 1 << j
        # Aligned full tiles have independent local terms. Bound their temporary
        # workspaces and retain the original order for all inter-tile operations.
        fast = fused and width == tile
        if training:
            n = length // tile
        elif fast:
            n = min(16, (end - pos) // width)
        else:
            n = min(4, (end - pos) // width) if width == tile and cache is not None else 1
        span = slice(pos - start, pos - start + n * width)

        def tiles(x):
            if not training:
                x = x[:, :, span]
            if n > 1:
                x = x.unflatten(2, (n, width)).movedim(2, 0).flatten(0, 1)
            return x.float()

        q_tile, k_tile, value, lam, decay = map(tiles, inputs)
        query = _tile_heads(q_tile, heads).reshape(n * batch, groups, heads // groups, width, key_dim)
        key = _tile_heads(k_tile, groups)
        lam = lam.reshape(n * batch, groups, heads // groups, width, -1)
        decay = decay.cumsum(-1)

        if query_heads == k.size(1):
            # Mamba-2 shares B and C within a projection group. QK is identical
            # for its heads, while decays, values and level weights remain head-specific.
            shared_scores = q_tile @ k_tile.transpose(-2, -1)
            scores = _tile_heads(shared_scores, heads).reshape(n * batch, groups, heads // groups, width, width)
        else:
            scores = query @ key.unsqueeze(2).transpose(-2, -1)
        if fast:
            from .triton_local import local_scores
            from .triton_scan import scan
            y = local_scores(scores, lam, decay) @ value.unsqueeze(2)
        elif width == 1 and cache is not None:
            # The lone diagonal pair has level 0 and unit decay.
            y = (scores * lam[..., :1]) @ value.unsqueeze(2)
        else:
            # For a local causal pair (t,s), the most significant differing bit
            # selects the left sibling of t's path. Diagonal pairs read level 0.
            if width not in tile_indices:
                ids = torch.arange(width, device=q.device)
                xor = ids[:, None] ^ ids
                levels = torch.bucketize(xor.contiguous(), 2 ** torch.arange(j + 1, device=q.device), right=True)
                tile_indices[width] = levels, ids[:, None] < ids
            levels, future = tile_indices[width]
            factor = lam.gather(-1, levels.expand(*lam.shape[:-2], width, width))
            delta = decay.unsqueeze(-1) - decay.unsqueeze(-2)
            gate = delta.masked_fill_(future, -torch.inf).exp_()
            if cache is None:
                factor = scores * factor * gate.unsqueeze(2)
            else:
                factor.mul_(scores).mul_(gate.unsqueeze(2))
            y = factor @ value.unsqueeze(2)

        last = decay[..., -1:]
        read_decay = decay.exp().unsqueeze(2)
        if fast:
            decayed = key * (last - decay).exp().unsqueeze(-1)
            states = decayed.transpose(-2, -1) @ value
            out, live = scan(query, states, last.exp(), lam, read_decay, y, live)
            outputs.append(out)
            pos += n * width
            continue
        if cache is None:
            # Preserve separate read and carry gradient paths during training.
            carry = last.exp().unsqueeze(-1)
            scales = lam[..., 1:]
        else:
            carry = read_decay[..., -1:]
            scales = read_decay.unsqueeze(-1) * lam[..., 1:]
        if width > 1 or cache is None:
            key = key * (last - decay).exp().unsqueeze(-1)
        states = key.transpose(-2, -1) @ value
        parts = (states, query, scales, carry, y, read_decay)
        for state, query_i, scales_i, carry_decay, y_i, read_i in zip(*(x.split(batch) for x in parts)):
            for level, prev in live.items():
                read = query_i @ prev.unsqueeze(2)
                scale = scales_i[..., level, None]
                if cache is None:
                    y_i = y_i + read * (read_i.unsqueeze(-1) * scale)
                    live[level] = prev * carry_decay
                else:
                    # Only active states are read. Update them in place after this read.
                    y_i.add_(read.mul_(scale))
                    prev.mul_(carry_decay)
            outputs.append(y_i.reshape(batch, heads, width, value_dim).to(v.dtype))

            # Advance the binary carry one tile at a time, exactly as at decode.
            level = j
            while level in live:
                state = live.pop(level) + state
                level += 1
            live[level] = state
            pos += width

    if cache is not None:
        for level, state in live.items():
            cache.states[level].copy_(state)
        cache.count = end
    return (outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)), live


class _Replay(torch.autograd.Function):
    """Bound 32K backward memory to one group without a second per-op checkpoint graph."""

    @staticmethod
    def forward(ctx, levels, tile, indices, fused, *args):
        # All tensors are positional so the outer decoder checkpoint can
        # release them. Only level IDs and the shared local mask are metadata.
        ctx.save_for_backward(*args)
        ctx.levels, ctx.tile, ctx.indices, ctx.fused = levels, tile, indices, fused
        state = dict(zip(levels, args[5:], strict=True))
        out, state = _scan(args[:5], state, None, tile, indices, training=True, fused=fused)
        return out, tuple(state), *state.values()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, _, *dstate):
        # Replay the same FP32 scan. Carry gradients flow across every boundary.
        args = tuple(t.detach().requires_grad_() for t in ctx.saved_tensors)
        state = dict(zip(ctx.levels, args[5:], strict=True))
        with torch.enable_grad(), torch.autocast(args[0].device.type, enabled=False):
            out, state = _scan(args[:5], state, None, ctx.tile, ctx.indices, training=True, fused=ctx.fused)
        grads = torch.autograd.grad((out, *state.values()), args, (dy, *dstate))
        return None, None, None, None, *grads
