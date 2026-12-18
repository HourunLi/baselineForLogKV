"""Method choices and PyramidKV settings, without torch.

The CLI resolves and validates every method option here, so ``--print-config``
shows the final settings and the per-layer budget schedule without importing
torch; :class:`pyramidkv.compressor.PyramidKVCompressor` adds the tensor
operations on top of :class:`PyramidKVSettings`.
"""

from __future__ import annotations

METHODS = ("pyramidkv", "fullkv")
POOLINGS = ("avgpool", "maxpool")
GQA_SCORE_AGGS = ("mean", "max", "sum")
GRANULARITIES = ("kv_head", "query_head")
# How a scored continuation meets the cache: after the compressed context, or inside one prefill.
LOGLIKELIHOOD_MODES = ("compress_context", "single_forward")


def matched_capacities(layers: int, window: int, slots: int, window_size: int, beta: int) -> list[int]:
    """Distribute whole-layer KV slots, including each layer's protected recent window."""
    if not layers * window_size <= slots <= layers * window:
        raise ValueError(f"Cannot distribute {slots} slots over {layers} layers of [{window_size}, {window}]")
    mean, remainder = divmod(slots, layers)
    older = mean - window_size
    spread = min(older - older // beta, window - mean)
    # Round toward zero so opposite layers cancel, then use spare slots from the bottom up.
    capacities = []
    for layer in range(layers):
        numerator = spread * (layers - 1 - 2 * layer)
        offset = abs(numerator) // max(1, layers - 1)
        capacity = mean + (offset if numerator >= 0 else -offset)
        if remainder and capacity < window:
            capacity += 1
            remainder -= 1
        capacities.append(capacity)
    return capacities


class PyramidKVSettings:
    name = "pyramidkv"

    def __init__(self, num_hidden_layers: int, max_capacity_prompt: int = 2048, window_size: int = 8,
                 kernel_size: int = 7, pooling: str = "maxpool", beta: int = 20, gqa_score_agg: str = "mean",
                 streaming: bool = False):
        if window_size < 1 or max_capacity_prompt - window_size <= 0:
            raise ValueError("PyramidKV requires 0 < window_size < max_capacity_prompt")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd number so pooling keeps the sequence length")
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if gqa_score_agg not in GQA_SCORE_AGGS:
            raise ValueError(f"gqa_score_agg must be one of {GQA_SCORE_AGGS}")
        if beta < 1:
            raise ValueError("beta must be >= 1")
        self.num_hidden_layers = num_hidden_layers
        self.max_capacity_prompt = max_capacity_prompt
        self.window_size = window_size
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.beta = beta
        self.gqa_score_agg = gqa_score_agg
        # Streaming PyramidKV selects after every forward, prompt chunks included, against fixed layer budgets.
        self.streaming = bool(streaming)

    def config(self) -> dict:
        return dict(method=self.name, max_capacity_prompt=self.max_capacity_prompt, window_size=self.window_size,
                    kernel_size=self.kernel_size, pooling=self.pooling, beta=self.beta,
                    gqa_score_agg=self.gqa_score_agg, streaming=self.streaming)

    def stream_capacity(self, layer_idx: int) -> int:
        """Older entries a streaming layer keeps besides the window: the pyramid of an unbounded prompt."""
        budget = self.max_capacity_prompt - self.window_size
        min_num = budget // self.beta
        max_num = budget * 2 - min_num
        steps = (max_num - min_num) // (self.num_hidden_layers - 1) if self.num_hidden_layers > 1 else 0
        return max_num - layer_idx * steps

    def stream_schedule(self) -> list[int]:
        """Entries per layer (older + window) that a streaming cache never exceeds."""
        return [self.stream_capacity(layer) + self.window_size for layer in range(self.num_hidden_layers)]

    def layer_capacity(self, layer_idx: int, q_len: int) -> int | None:
        """Older entries kept in ``layer_idx`` for a ``q_len``-token prompt; ``None`` keeps everything."""
        window, budget = self.window_size, self.max_capacity_prompt
        if q_len < budget:
            return None
        if q_len < (budget - window) * 2:
            return budget - window  # too short for a pyramid: uniform SnapKV budget
        min_num = (budget - window) // self.beta
        max_num = (budget - window) * 2 - min_num
        if max_num >= q_len - window:
            max_num = q_len - window
            min_num = (budget - window) * 2 - max_num
        steps = (max_num - min_num) // (self.num_hidden_layers - 1) if self.num_hidden_layers > 1 else 0
        return max_num - layer_idx * steps

    def budget_schedule(self, q_len: int) -> list[int]:
        """Total entries per layer (selected + window) for a prompt of ``q_len`` tokens."""
        if self.streaming:
            return [min(q_len, entries) for entries in self.stream_schedule()]
        out = []
        for layer in range(self.num_hidden_layers):
            capacity = self.layer_capacity(layer, q_len)
            out.append(q_len if capacity is None else capacity + self.window_size)
        return out
