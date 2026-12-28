"""NVIDIA Hybrid residual GQA block. Megatron packs [Q..., K, V] per group, without RoPE."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.backends.cuda import SDPAParams, can_use_flash_attention
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right


class HybridAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config.n_embd, config.n_head
        self.groups = config.n_query_groups
        if width % heads or heads % self.groups:
            raise ValueError("width must be divisible by heads and heads by KV groups")
        self.head_dim = width // heads
        self.queries = heads // self.groups
        self.capacity = config.block_size
        self.norm = nn.RMSNorm(width, eps=config.norm_eps)
        self.qkv = nn.Linear(width, width + 2 * self.groups * self.head_dim, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.register_buffer("k_cache", None, persistent=False)
        self.register_buffer("v_cache", None, persistent=False)
        self.position = 0

    def reset_cache(self, batch):
        if self.k_cache is None or self.k_cache.size(0) != batch:
            shape = (batch, self.capacity, self.groups, self.head_dim)
            self.k_cache = self.qkv.weight.new_empty(shape)
            self.v_cache = self.qkv.weight.new_empty(shape)
        # Only the written prefix is visible to attention.
        self.position = 0

    def cache_budget(self):
        if self.k_cache is None:
            return 0, 0
        allocated = self.k_cache.nbytes + self.v_cache.nbytes
        return allocated, allocated // self.capacity * self.position

    def forward(self, x, cached=False):
        batch, length, _ = x.shape
        if cached and (self.k_cache is None or self.k_cache.size(0) != batch):
            raise ValueError("call reset_cache(batch) before cached evaluation")
        start = self.position if cached else 0
        end = start + length
        if end > self.capacity:
            raise ValueError("sequence exceeds the attention window")

        packed = self.qkv(self.norm(x)).view(batch, length, self.groups, self.queries + 2, self.head_dim)
        q = packed[..., :-2, :].flatten(2, 3)
        k, v = packed[..., -2, :], packed[..., -1, :]
        if cached:
            self.k_cache[:, start:end].copy_(k)
            self.v_cache[:, start:end].copy_(v)
            k, v = self.k_cache[:, :end], self.v_cache[:, :end]

        y = self._attend(q, k, v)
        out = x + self.proj(y.transpose(1, 2).reshape_as(x))
        if cached:
            self.position = end
        return out

    @staticmethod
    def _attend(q, k, v):
        length, end = q.size(1), k.size(1)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        # Decode sees every written key. Chunk queries align with the end of the prefix.
        bias = causal_lower_right(length, end) if 1 < length < end else None
        causal = length == end and length > 1
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if q.is_cuda else nullcontext():
            # CausalBias may materialize a dense mask before SDPA can reject a fallback.
            if q.is_cuda and bias is not None and not can_use_flash_attention(
                SDPAParams(q, k, v, None, 0.0, False, True)
            ):
                raise RuntimeError("Hybrid GQA requires CUDA Flash SDPA for chunked prefill")
            return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=causal, enable_gqa=True)

    @torch.no_grad()
    def check_window(self):
        """Probe the end of the real KV allocation before any requests, without advancing the cache."""
        if self.position or self.k_cache is None:
            raise ValueError("Window check requires an empty, allocated cache")
        k, v = self.k_cache, self.v_cache
        split = self.capacity // 2
        # Zero scores give uniform attention, so the answer is the visible fraction of ones.
        k.zero_()
        v[:, :split].zero_()
        v[:, split:].fill_(1)
        for length in (min(64, self.capacity), 1):
            q = k.new_zeros((k.size(0), length, self.groups * self.queries, self.head_dim))
            out = self._attend(q, k, v)
            visible = torch.arange(self.capacity - length + 1, self.capacity + 1, device=k.device)
            expected = (visible - split).clamp_min(0) / visible.float()
            torch.testing.assert_close(out.float(), expected[None, None, :, None].expand_as(out),
                                       rtol=0, atol=.01)
