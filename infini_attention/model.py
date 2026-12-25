"""Qwen3 with causal segment-local SDPA and an additive Infini memory per KV head."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb, rotate_half

from lla_bench.litgpt.chunked_loss import chunked_linear_cross_entropy


def check_base_config(config, base):
    expected = dict(model_type="qwen3", num_hidden_layers=36, hidden_size=4096, intermediate_size=12288,
                    num_attention_heads=32, num_key_value_heads=8, head_dim=128, vocab_size=151936,
                    tie_word_embeddings=False, max_position_embeddings=32768)
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected original HF Qwen3-8B-Base geometry at {base}")


class SegmentCache:
    def __init__(self, cfg, batch, weight):
        shape = (batch, cfg.num_key_value_heads)
        d = cfg.head_dim
        self.k = weight.new_empty((*shape, cfg.infini_segment_length, d))
        self.v = torch.empty_like(self.k)
        self.m = weight.new_zeros((*shape, d, d), dtype=torch.float32)
        self.z = weight.new_zeros((*shape, d, 1), dtype=torch.float32)
        self.count = 0

    def reset(self):
        self.count = 0
        self.m.zero_()
        self.z.zero_()


class SegmentLayer(nn.Module):
    def __init__(self, original, cfg):
        super().__init__()
        self.self_attn = original.self_attn
        self.input_layernorm = original.input_layernorm
        self.post_attention_layernorm = original.post_attention_layernorm
        self.mlp = original.mlp
        self.segment = cfg.infini_segment_length
        self.pre_rope = getattr(cfg, "infini_pre_rope", False)
        self.groups = cfg.num_key_value_heads
        self.heads = cfg.num_attention_heads
        self.dim = cfg.head_dim
        # Learned offsets are relative to the initial gate logit of -2.
        self.memory_gate = nn.Parameter(original.self_attn.q_proj.weight.new_zeros(self.heads))
        self.cache = None

    def piece(self, x, cos, sin, m, z, offset, mlp_chunk):
        batch, length, _ = x.shape
        hidden = self.input_layernorm(x)
        attn = self.self_attn
        def project(proj, heads):
            return proj(hidden).reshape(batch, length, heads, self.dim).transpose(1, 2)
        q = attn.q_norm(project(attn.q_proj, self.heads))
        k = attn.k_norm(project(attn.k_proj, self.groups))
        v = project(attn.v_proj, self.groups)
        if not self.pre_rope:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        end = offset + length
        if self.cache is not None:
            self.cache.k[:, :, offset:end].copy_(k)
            self.cache.v[:, :, offset:end].copy_(v)
            k, v = self.cache.k[:, :, :end], self.cache.v[:, :, :end]
        # The paper keeps position out of both memory reads and writes. Store
        # only raw K, rotating the active segment temporarily for local SDPA.
        local_q, local_k = q, k
        if self.pre_rope:
            cos, sin = cos[:, None], sin[:, None]
            local_q = q * cos[:, :, offset:] + rotate_half(q) * sin[:, :, offset:]
            local_k = k * cos + rotate_half(k) * sin
        # Align the queries with the cached suffix without a dense mask on Flash SDPA.
        mask = causal_lower_right(length, end) if offset and length > 1 else None
        local = F.scaled_dot_product_attention(
            local_q, local_k, v, attn_mask=mask, is_causal=offset == 0 and length > 1,
            enable_gqa=self.heads != self.groups)
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Flatten the four query heads in each group into the sequence dimension.
            query = (F.elu(q.float()) + 1).reshape(batch, self.groups, -1, self.dim)
            memory = ((query @ m) / (query @ z).clamp_min(1e-8)).reshape_as(q)
            if end == self.segment:
                key = F.elu(k.float()) + 1
                update = key.transpose(-1, -2) @ v.float()
                norm = key.sum(dim=-2).unsqueeze(-1)
                if self.cache is not None and not torch.is_grad_enabled():
                    m.add_(update)
                    z.add_(norm)
                else:
                    m = m + update
                    z = z + norm
        gate = (self.memory_gate.float() - 2.0).sigmoid()[None, :, None, None]
        out = torch.lerp(local.float(), memory, gate).to(x.dtype)
        x = x + attn.o_proj(out.transpose(1, 2).reshape(batch, length, -1))
        if not mlp_chunk or length <= mlp_chunk:
            return x + self.mlp(self.post_attention_layernorm(x)), m, z
        pieces = [part + self.mlp(self.post_attention_layernorm(part))
                  for part in x.split(mlp_chunk, dim=1)]
        return torch.cat(pieces, dim=1), m, z

    def forward(self, x, cos, sin, mlp_chunk):
        cache = self.cache
        if cache is None:
            m = x.new_zeros((x.size(0), self.groups, self.dim, self.dim), dtype=torch.float32)
            z = x.new_zeros((x.size(0), self.groups, self.dim, 1), dtype=torch.float32)
            offset = 0
        else:
            m, z = cache.m, cache.z
            offset = cache.count % self.segment
        prefix = offset if self.pre_rope else 0
        parts = []
        start = 0
        while start < x.size(1):
            end = min(x.size(1), start + self.segment - offset)
            # Only the first piece can have keys from an earlier call.
            span = slice(0 if start == 0 else prefix + start, prefix + end)
            args = (x[:, start:end], cos[:, span], sin[:, span], m, z, offset, mlp_chunk)
            if self.training:
                y, m, z = checkpoint(self.piece, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                y, m, z = self.piece(*args)
            parts.append(y)
            offset = (offset + end - start) % self.segment
            start = end
        if cache is not None:
            if m is not cache.m:
                cache.m.copy_(m)
                cache.z.copy_(z)
            cache.count += x.size(1)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class InfiniLM(Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        if config.infini_segment_length < 1 or config.num_attention_heads % config.num_key_value_heads:
            raise ValueError("invalid Infini segment length or GQA geometry")
        self.model.layers = nn.ModuleList(SegmentLayer(layer, config) for layer in self.model.layers)
        self.max_seq_length = config.max_position_embeddings
        self.mlp_chunk = 2048

    @classmethod
    def load_local(cls, folder, *, base=False, segment=None, window=None, yarn=None, dtype=torch.bfloat16,
                   pre_rope=None, device="cpu"):
        cfg = Qwen3Config.from_pretrained(folder, local_files_only=True)
        raw = json.loads((Path(folder) / "config.json").read_text())
        if base == hasattr(cfg, "infini_segment_length") or raw.get("model_type") != "qwen3":
            raise ValueError(f"unexpected checkpoint type for {'base' if base else 'Infini'}: {folder}")
        if base:
            cfg.infini_pre_rope = bool(pre_rope)
        elif pre_rope is not None and raw.get("infini_pre_rope", False) is not pre_rope:
            raise ValueError("checkpoint memory position encoding does not match the selected protocol")
        if base or segment is not None:
            cfg.infini_segment_length = 2048 if segment is None else segment
        if yarn:
            if yarn["original_max_seq_len"] != cfg.max_position_embeddings:
                raise ValueError("YaRN original context must match the Qwen base")
            cfg.rope_scaling = {"rope_type": "yarn", "factor": float(yarn["factor"]),
                                "beta_fast": yarn["beta_fast"], "beta_slow": yarn["beta_slow"]}
        if not base and getattr(cfg, "infini_pre_rope", False) and dtype != torch.float32:
            model = cls._load_mixed_cpt(Path(folder), cfg, dtype, device)
            model.max_seq_length = window or cfg.max_position_embeddings
            return model
        model, info = cls.from_pretrained(Path(folder), config=cfg, output_loading_info=True,
                                          torch_dtype=dtype, local_files_only=True, attn_implementation="sdpa")
        expected = {f"model.layers.{i}.memory_gate" for i in range(cfg.num_hidden_layers)} if base else set()
        if set(info["missing_keys"]) != expected or any(info[k] for k in ("unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"incomplete model transfer: {info}")
        if base:
            for layer in model.model.layers:
                if pre_rope:
                    layer.memory_gate = nn.Parameter(torch.zeros_like(layer.memory_gate, dtype=torch.float32))
                else:
                    nn.init.zeros_(layer.memory_gate)
        model.max_seq_length = window or cfg.max_position_embeddings
        return model.to(device)

    @classmethod
    def _load_mixed_cpt(cls, folder, cfg, dtype, device):
        """Stream the FP32 export to the evaluation device, retaining FP32 gates."""
        from safetensors import safe_open

        with torch.device("meta"):
            model = cls(cfg)
        # RoPE frequencies are computed on CPU by HF and are absent from the state dict.
        model.model.rotary_emb = Qwen3RotaryEmbedding(cfg).to(device)
        index = folder / "model.safetensors.index.json"
        shards = json.loads(index.read_text())["weight_map"] if index.is_file() else None
        files = sorted(set(shards.values())) if shards is not None else ["model.safetensors"]
        state = {}
        for filename in files:
            if Path(filename).name != filename:
                raise ValueError(f"invalid checkpoint asset name: {filename}")
            with safe_open(folder / filename, framework="pt", device="cpu") as weights:
                for name in weights.keys():
                    if name in state or (shards is not None and shards.get(name) != filename):
                        raise ValueError(f"incorrect Infini shard for {name}")
                    tensor = weights.get_tensor(name)
                    if name.endswith(".memory_gate"):
                        if tensor.dtype != torch.float32:
                            raise ValueError(f"expected FP32 Infini memory gate {name}")
                    else:
                        tensor = tensor.to(dtype)
                    state[name] = tensor.to(device)
        if shards is not None and state.keys() != shards.keys():
            raise ValueError("incomplete Infini shard index")
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()

    def set_cache(self, batch=1):
        if self.training:
            raise ValueError("mutable caches are for inference only")
        for layer in self.model.layers:
            layer.cache = SegmentCache(self.config, batch, self.lm_head.weight)

    def reset_cache(self):
        for layer in self.model.layers:
            layer.cache.reset()

    def forward(self, idx, input_pos=None, input_pos_maxp1=None, lm_head_start=None, targets=None):
        if input_pos is not None:
            cache = self.model.layers[0].cache
            if cache is None or self.training:
                raise ValueError("streaming requires an evaluation cache")
            start = cache.count
            end = start + idx.size(1)
            compact = isinstance(input_pos, range)
            valid = input_pos == range(start, end) if compact else torch.equal(
                input_pos, torch.arange(start, end, device=idx.device))
            if end > self.max_seq_length or not valid:
                raise ValueError("expected contiguous positions inside the configured window")
            prefix = start % self.config.infini_segment_length if getattr(self.config, "infini_pre_rope", False) else 0
            if compact or prefix:
                input_pos = torch.arange(start - prefix, end, device=idx.device)
        else:
            if idx.size(1) > self.max_seq_length or getattr(self.model.layers[0], "cache", None) is not None:
                raise ValueError("invalid uncached input")
            input_pos = torch.arange(idx.size(1), device=idx.device)
        x = self.model.embed_tokens(idx)
        if self.training and getattr(self.config, "infini_pre_rope", False) and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        cos, sin = self.model.rotary_emb(x, input_pos.unsqueeze(0))
        for layer in self.model.layers:
            x = layer(x, cos, sin, self.mlp_chunk)
        if targets is not None:
            return chunked_linear_cross_entropy(self.model.norm(x), self.lm_head.weight, targets, chunk_size=1024)
        return self.lm_head(self.model.norm(x[:, lm_head_start or 0:]))
