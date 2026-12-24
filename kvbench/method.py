"""StreamingLLM variant using absolute post-RoPE keys and four sinks.

Independently implements the visibility rule in HourunLi/LogKV, Apache-2.0,
litgpt/sinkwindow_cache.py at e17a5bcf6e13027cea989bfb5a5f1366b9c137e7.
Keep history chronological for FlashAttention instead of using a ring.
The 8B evaluation uses four sinks and a budget-sized window, without CPT
or position remapping. The reference 1.7B eval YAML used 16 sinks.
"""

NAME = "StreamingLLM"
SOURCE_FILES = ["kvbench/method.py"]
SINKS = 4


def plan(window, target_bytes, layers, groups, dim, reserve):
    entry = layers * groups * dim * 4
    slots = min(window, target_bytes // entry)
    capacity = slots - reserve
    if reserve < 0 or capacity <= SINKS:
        raise ValueError("StreamingLLM requires room for the suffix, four sinks and a recent token")
    return dict(document_capacities=[capacity] * layers, allocated_bytes=slots * entry,
                kv_slots_per_layer=slots, sink_size=SINKS, recent_window=capacity - SINKS,
                position_policy="absolute_post_rope", metadata_bytes=0,
                allocation="BF16 KV including suffix, Python length counter only")


def _flash_window(q, k, v, recent):
    from flash_attn import flash_attn_func

    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    # The disjoint partitions share one softmax via their log-normalizers.
    # FlashAttention's left boundary is inclusive. The current row counts toward W.
    sinks, sink_lse, _ = flash_attn_func(q, k[:, :SINKS], v[:, :SINKS], return_attn_probs=True)
    local, local_lse, _ = flash_attn_func(q, k[:, SINKS:], v[:, SINKS:], causal=True,
                                          window_size=(recent - 1, 0), return_attn_probs=True)
    fraction = (sink_lse - local_lse).sigmoid().transpose(1, 2).unsqueeze(-1)
    return local.float().lerp_(sinks.float(), fraction).to(q.dtype).transpose(1, 2)


def _cpu_window(q, k, v, recent):
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    # CPU reference. Bound the score workspace independently of the prefill chunk.
    keys = torch.arange(k.size(2))
    start = k.size(2) - q.size(2)
    outputs = []
    for part in q.split(32, dim=2):
        rows = torch.arange(start, start + part.size(2))[:, None]
        visible = (keys <= rows) & ((keys < SINKS) | (rows - keys < recent))
        outputs.append(scaled_dot_product_attention(part, k, v, attn_mask=visible, enable_gqa=True))
        start += part.size(2)
    return torch.cat(outputs, dim=2)


class Cache:
    def __init__(self, weight, groups, dim, slots, recent):
        self.k = weight.new_empty(1, groups, slots, dim)
        self.v = weight.new_empty(self.k.shape)
        self.allocated_bytes = self.k.untyped_storage().nbytes() + self.v.untyped_storage().nbytes()
        self.recent = recent
        self.window_capacity = SINKS + recent
        self.reset()

    def reset(self):
        self.length = 0

    def prefill(self, q, k, v, causal):
        import torch

        end = self.length + q.size(2)
        capacity = self.window_capacity
        if end <= capacity:
            self.k[:, :, self.length:end].copy_(k)
            self.v[:, :, self.length:end].copy_(v)
            self.length = end
            return causal(q, self.k[:, :, :end], self.v[:, :, :end])

        # Only the active layer needs a temporary chronological view. Keep the
        # previous window intact until even the earliest query has attended.
        keys = torch.cat((self.k[:, :, :self.length], k), dim=2)
        values = torch.cat((self.v[:, :, :self.length], v), dim=2)
        prefix = None
        if self.length < SINKS:
            # A first chunk larger than the whole cache still has causal sink rows.
            n = SINKS - self.length
            prefix = causal(q[:, :, :n], keys[:, :, :SINKS], values[:, :, :SINKS])
            self.k[:, :, :SINKS].copy_(keys[:, :, :SINKS])
            self.v[:, :, :SINKS].copy_(values[:, :, :SINKS])
            q = q[:, :, n:]
        attend = _flash_window if q.is_cuda else _cpu_window
        output = attend(q, keys, values, self.recent)
        self.k[:, :, SINKS:capacity].copy_(keys[:, :, -self.recent:])
        self.v[:, :, SINKS:capacity].copy_(values[:, :, -self.recent:])
        self.length = capacity
        return output if prefix is None else torch.cat((prefix, output), dim=2)


def build(model, plan, reserve):
    cfg = model.config
    caches = [Cache(layer.attn.qkv.weight, cfg.n_query_groups, cfg.head_size,
                    plan["kv_slots_per_layer"], plan["recent_window"]) for layer in model.transformer.h]
    if sum(c.allocated_bytes for c in caches) != plan["allocated_bytes"]:
        raise ValueError("StreamingLLM allocation disagrees with BF16 budget")
    return caches
