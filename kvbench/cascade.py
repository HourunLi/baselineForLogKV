"""Cascading KV Cache on normalized, pre-RoPE Qwen3 states. See docs/cascade.md."""
import torch

from ._vendor.niahlogkv.litgpt.model import apply_rope


def _retained(scores: torch.Tensor, capacity: int, levels: int, seen: int) -> tuple[int, torch.Tensor]:
    """Return the unchanged KV prefix length and suffix indices, excluding sinks."""
    width = capacity // levels
    index = torch.arange(scores.size(-1), device=scores.device).expand_as(scores)
    # Upstream eager_fill includes the *first* overflow, even at non-pow2 capacities.
    first = int(seen <= capacity)
    old, incoming = index[..., first:capacity + first], index[..., capacity + first:]
    time = max(seen, capacity + 1)
    unchanged = 0
    keep = []

    def compete(a, b):
        return torch.where(scores.gather(-1, b) >= scores.gather(-1, a), b, a)

    for level in range(levels):
        stop = capacity - level * width
        if incoming.size(-1) == 0:
            keep.append(old[..., :stop])
            break
        queue = old[..., stop - width:stop]
        if level:
            # Each level receives evictions twice as often as it advances. A
            # non-advancing arrival competes with the newest slot, ties go to it.
            period = 1 << level
            if time % period:
                newest = compete(queue[..., -1:], incoming[..., :1])
                if not first and incoming.size(-1) == 1:
                    # A non-advancing level can replace only its newest entry. All
                    # older KV stay in place, though their EMA scores still change.
                    unchanged = stop - 1
                    keep.append(newest)
                    break
                queue = torch.cat((queue[..., :-1], newest), -1)
                incoming = incoming[..., 1:]
                time += period // 2
            pairs = incoming.size(-1) // 2 * 2
            if pairs:
                winners = compete(incoming[..., :pairs:2], incoming[..., 1:pairs:2])
                incoming = torch.cat((winners, incoming[..., pairs:]), -1)
        queue = torch.cat((queue, incoming), -1)
        incoming, kept = queue[..., :-width], queue[..., -width:]
        keep.append(kept)
    return unchanged, torch.cat(keep[::-1], -1)


def _torch_attention(q, k, v, decay):
    """Grouped causal attention and weighted column sums, with bounded query tiles."""
    _, heads, rows, dim = q.shape
    groups, length = k.shape[1:3]
    past = length - rows
    q = q.reshape(groups, heads // groups, rows, dim)
    if rows == 1:
        logits = torch.bmm(q.squeeze(2), k[0].transpose(1, 2))
        p = logits.mul_(dim ** -0.5).softmax(-1, dtype=torch.float32)
        output = torch.bmm(p.to(v.dtype), v[0])
        return output.view(1, heads, 1, dim), p.mul_(decay).view(1, heads, length)
    output = q.new_empty(q.shape)
    mass = q.new_zeros(groups, heads // groups, length, dtype=torch.float32)
    for start in range(0, rows, 64):
        end = min(start + 64, rows)
        stop = past + end
        x = q[:, :, start:end].flatten(1, 2)
        logits = torch.bmm(x, k[0, :, :stop].transpose(1, 2)).view(groups, heads // groups, end - start, stop)
        logits.mul_(dim ** -0.5)
        if end - start > 1:
            future = torch.ones(end - start, end - start, dtype=torch.bool, device=q.device).triu_(1)
            logits[..., past + start:].masked_fill_(future, -torch.inf)
        p = logits.softmax(-1, dtype=torch.float32)
        mass[..., :stop].add_((p * decay[start:end, None]).sum(-2))
        y = torch.bmm(p.to(v.dtype).flatten(1, 2), v[0, :, :stop])
        output[:, :, start:end] = y.view(groups, heads // groups, end - start, dim)
    return output.view(1, heads, rows, dim), mass.view(1, heads, length)


def causal(q, k, v):
    """Bottom-right causal GQA. CUDA must never create a quadratic score mask."""
    if q.is_cuda:
        from flash_attn import flash_attn_func
        y = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True)
        return y.transpose(1, 2)
    rows, length = q.size(2), k.size(2)
    mask = None if rows == 1 else torch.ones(rows, length, device=q.device, dtype=torch.bool).tril_(length - rows)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


class CascadeCache:
    """Per-layer, batch-one cache. K, V and non-sink EMA are the only private buffers."""

    beta = 0.9999999

    def __init__(self, capacity: int, cos: torch.Tensor, sin: torch.Tensor, sinks: int = 64, levels: int = 8):
        if levels <= 0 or not 0 <= sinks < capacity or (capacity - sinks) % levels:
            raise ValueError("Non-sink capacity must split into equal, nonempty levels")
        self.capacity, self.sinks, self.levels = capacity, sinks, levels
        self.cos, self.sin = cos, sin
        self.keys = self.values = self.scores = None
        self.reset()

    def reset(self, reserve=0):
        self.document_capacity = self.capacity - reserve
        if reserve < 0 or reserve % self.levels or self.document_capacity <= self.sinks:
            raise ValueError("Reserve must leave equal, nonempty document levels")
        self.document_tokens = None
        self.prefill_kept = self.prefix_tokens = 0
        self.isolate_prefix = False
        self.length = self.processed_tokens = 0
        self.first_compressed_read = None

    def freeze(self, prefix_tokens):
        self.document_tokens = self.processed_tokens
        self.prefill_kept = self.length
        if self.first_compressed_read is not None:
            self.first_compressed_read += prefix_tokens

    def _append(self, q, k, v):
        # Frozen document slots and their EMA never participate in another eviction.
        total = self.length + k.size(2)
        if total - self.prefill_kept > self.capacity - self.document_capacity:
            raise ValueError("KV append exceeds the reserved capacity")
        self.keys[..., self.length:total, :].copy_(k)
        self.values[..., self.length:total, :].copy_(v)
        self.processed_tokens += k.size(2)
        self.length = total
        if self.isolate_prefix:
            self.prefix_tokens = k.size(2)
            # The leading Math.Find question occupies [-prefix, 0) and sees only itself.
            cos = self.cos[:, 1:self.prefix_tokens + 1].flip(1)
            sin = -self.sin[:, 1:self.prefix_tokens + 1].flip(1)
            return causal(apply_rope(q, cos, sin), apply_rope(k, cos, sin), v)

        end = total - self.prefix_tokens
        q = apply_rope(q, self.cos[:, end - q.size(2):end], self.sin[:, end - q.size(2):end])
        cos, sin = self.cos[:, :end], self.sin[:, :end]
        if self.prefix_tokens:
            # Physical order is [compacted document, leading question, trailing suffix].
            d = self.prefill_kept
            cos = torch.cat((cos[:, :d], self.cos[:, 1:self.prefix_tokens + 1].flip(1), cos[:, d:]), 1)
            sin = torch.cat((sin[:, :d], -self.sin[:, 1:self.prefix_tokens + 1].flip(1), sin[:, d:]), 1)
        rotated = apply_rope(self.keys[..., :total, :], cos, sin)
        return causal(q, rotated, self.values[..., :total, :])

    @property
    def allocated_bytes(self):
        return sum(x.untyped_storage().nbytes() for x in (self.keys, self.values, self.scores) if x is not None)

    @torch.no_grad()
    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if k.shape != v.shape or q.size(0) != 1 or k.size(0) != 1 or q.size(1) % k.size(1) or q.shape[2:] != k.shape[2:]:
            raise ValueError("Expected batch-one grouped Q/K/V in [1, heads, tokens, dim] order")
        _, groups, count, dim = k.shape
        room = self.document_capacity - self.sinks
        if self.keys is None:
            self.keys = k.new_empty(1, groups, self.capacity, dim)
            self.values = torch.empty_like(self.keys)
            self.scores = k.new_empty(1, groups, self.capacity - self.sinks)
        if not self.isolate_prefix and self.first_compressed_read is None and self.processed_tokens > self.length:
            self.first_compressed_read = self.processed_tokens
        if self.document_tokens is not None:
            return self._append(q, k, v)
        total = self.length + count
        if total <= self.document_capacity:
            # Append directly. A strided view over the used positions is sufficient
            # for grouped attention, including flash-attn's last-dimension contract.
            self.keys[..., self.length:total, :].copy_(k)
            self.values[..., self.length:total, :].copy_(v)
            k, v = self.keys[..., :total, :], self.values[..., :total, :]
        elif self.length:
            k = torch.cat((self.keys[..., :self.length, :], k), -2)
            v = torch.cat((self.values[..., :self.length, :], v), -2)

        # Positions belong to the compacted timeline, including protected sinks.
        q = apply_rope(q, self.cos[:, self.length:total], self.sin[:, self.length:total])
        rotated = apply_rope(k, self.cos[:, :total], self.sin[:, :total])
        decay = 1 - self.beta
        if count > 1:
            decay = decay * self.beta ** torch.arange(count - 1, -1, -1, device=k.device, dtype=torch.float32)
        if q.is_cuda and count > 1:
            from .cascade_flash import flash_attention
            output, mass = flash_attention(q, rotated, v, decay)
        else:
            output, mass = _torch_attention(q, rotated, v, decay)
        scores = mass[..., self.sinks:].view(1, groups, q.size(1) // groups, -1).amax(2).to(k.dtype)
        old = max(self.length - self.sinks, 0)
        if old:
            scores[..., :old].add_(self.scores[..., :old] * self.beta ** count)

        if total > self.document_capacity:
            unchanged, keep = _retained(scores, room, self.levels, self.processed_tokens - self.sinks)
            if unchanged:
                self.scores[..., :unchanged].copy_(scores[..., :unchanged])
            self.scores[..., unchanged:room].copy_(scores.gather(-1, keep))
            selected = (keep + self.sinks).unsqueeze(-1).expand(-1, -1, -1, dim)
            for dest, src in ((self.keys, k), (self.values, v)):
                if self.length < self.sinks:
                    dest[..., :self.sinks, :].copy_(src[..., :self.sinks, :])
                torch.gather(src, -2, selected, out=dest[..., self.sinks + unchanged:self.document_capacity, :])
        else:
            self.scores[..., :scores.size(-1)].copy_(scores)
        self.length = min(total, self.document_capacity)
        self.processed_tokens += count
        return output
