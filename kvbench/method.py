"""H2O document compression. The evaluator appends the unseen question without scoring it."""

from h2okv.logkv_budget import streaming_budget

NAME = "H2O"
SOURCE_FILES = ["h2okv/__init__.py", "h2okv/logkv_budget.py", "h2okv/compressor.py",
                "h2okv/options.py", "h2okv/fused_scores.py"]
CHUNK = 2048


def plan(window, target_bytes, layers, groups, dim, reserve):
    # The temporary prefill slots become exact suffix slots when the document is frozen.
    slack = max(CHUNK, reserve)
    capacity, entry, slack_bytes = streaming_budget(target_bytes, slack, layers * groups, 4 * dim)
    return dict(document_capacities=[capacity] * layers, allocated_bytes=entry * capacity + slack_bytes,
                kv_slots_per_layer=capacity + slack, score_slots_per_layer=capacity,
                prefill_chunk_size=CHUNK, score_chunk_size=256, gqa_score_agg="mean",
                recent_window=capacity // 2, score_dtype="float32", shared_append_slots=slack)


class Cache:
    def __init__(self, weight, groups, dim, compressor, slots):
        import torch

        self.compressor = compressor
        self.k = weight.new_empty(1, groups, slots, dim)
        self.v = torch.empty_like(self.k)
        self.scores = weight.new_empty(1, groups, compressor.max_capacity_prompt, dtype=torch.float32)
        self.allocated_bytes = sum(x.untyped_storage().nbytes() for x in (self.k, self.v, self.scores))
        self.reset()

    def reset(self):
        self.length = 0

    def prefill(self, q, k, v, causal):
        from h2okv.compressor import attention_with_scores

        if q.size(2) > CHUNK:
            raise ValueError(f"H2O prefill exceeds {CHUNK} tokens")
        end = self.length + q.size(2)
        self.k[:, :, self.length:end].copy_(k)
        self.v[:, :, self.length:end].copy_(v)
        keys, values = self.k[:, :, :end], self.v[:, :, :end]
        output, mass = attention_with_scores(q, keys, values, self.compressor.gqa_score_agg,
                                             self.compressor.score_chunk_size)
        if self.length:
            mass[..., :self.length].add_(self.scores[..., :self.length])
        kept = self.compressor.evict(mass, keys, values)
        if kept is not None:
            keys, values, mass = kept
            self.k[:, :, :keys.size(2)].copy_(keys)
            self.v[:, :, :values.size(2)].copy_(values)
        self.length = mass.size(-1)
        self.scores[..., :self.length].copy_(mass)
        return output


def build(model, plan, reserve):
    from h2okv.compressor import H2OCompressor

    compressor = H2OCompressor(max_capacity_prompt=plan["score_slots_per_layer"],
                               window_size=plan["recent_window"], streaming=True,
                               score_chunk_size=plan["score_chunk_size"], gqa_score_agg=plan["gqa_score_agg"])
    cfg = model.config
    caches = [Cache(layer.attn.qkv.weight, cfg.n_query_groups, cfg.head_size, compressor,
                    plan["kv_slots_per_layer"]) for layer in model.transformer.h]
    if sum(cache.allocated_bytes for cache in caches) != plan["allocated_bytes"]:
        raise ValueError("H2O allocation disagrees with BF16 budget")
    return caches
