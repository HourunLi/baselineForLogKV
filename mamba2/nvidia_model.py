"""NVIDIA pure and Hybrid Mamba-2 8B, Megatron-LM df61e60 (Apache-2.0).

The TP=1 release packs [z, x, B, C, dt] in the same order as our SSD mixer.
Reuse its grouped gated RMSNorm and FP32 recurrent state, without the Qwen MLP.
"""
import argparse
import io
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from hybrid_attention import HybridAttention
from mamba_model import Mamba2Mixer, MambaLM


@dataclass
class NvidiaConfig:
    block_size: int
    n_layer: int = 56
    n_embd: int = 4096
    padded_vocab_size: int = 256000
    mamba_inner: int = 8192
    mamba_head_dim: int = 64
    mamba_groups: int = 8
    mamba_state_dim: int = 128
    norm_eps: float = 1e-5
    inference_mlp_chunk_size: int = 0
    mamba2: bool = True
    norm_class = nn.RMSNorm


class NvidiaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = config.norm_class(config.n_embd, eps=config.norm_eps)
        self.mixer = Mamba2Mixer(config, fused_rounding=True)

    def forward(self, x, cached=False):
        return x + self.mixer(self.norm(x), cached)


@dataclass
class HybridConfig(NvidiaConfig):
    # NVIDIA 128K release, from the actual TP=1 layer keys. No position embeddings.
    pattern: str = "M-M-M--M-M*-M-M-M-M--M*-M-M-M-M-M*--M-M-M-M-M*-M--M-M-M-"
    n_head: int = 32
    n_query_groups: int = 8


class HybridMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.n_embd
        self.norm = nn.RMSNorm(width, eps=config.norm_eps)
        self.fc1 = nn.Linear(width, 4 * width, bias=False)
        self.fc2 = nn.Linear(4 * width, width, bias=False)

    def forward(self, x, cached=False):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class HybridLM(MambaLM):
    def __init__(self, config):
        if len(config.pattern) != config.n_layer:
            raise ValueError("Hybrid layer pattern does not match n_layer")
        kinds = {"M": NvidiaBlock, "-": HybridMLP, "*": HybridAttention}
        super().__init__(config, blocks=(kinds[k](config) for k in config.pattern))

    def reset_cache(self, batch=1):
        for block in self.transformer.h:
            if isinstance(block, NvidiaBlock):
                block.mixer.reset_cache(batch)
            elif isinstance(block, HybridAttention):
                block.reset_cache(batch)
        self.position = 0

    def cache_budget(self):
        recurrent = allocated = used = layer_groups = 0
        for block in self.transformer.h:
            if isinstance(block, NvidiaBlock):
                recurrent += block.mixer.conv_state.nbytes + block.mixer.ssm_state.nbytes
            elif isinstance(block, HybridAttention):
                if block.position != self.position:
                    raise ValueError("Hybrid KV and recurrent positions differ")
                capacity, logical = block.cache_budget()
                allocated += capacity
                used += logical
                layer_groups += block.k_cache.size(0) * block.groups
        return {"kind": "mamba2_hybrid", "recurrent_bytes": recurrent,
                "layer_group_count": layer_groups,
                "kv_allocated_bytes": allocated, "kv_used_bytes": used,
                "persistent_cache_bytes": recurrent + allocated}


class _UnusedMetadata:
    """Discard Megatron's model-type enum and NumPy RNG state without importing their loaders."""
    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        pass


def _megatron_key(key, pattern=""):
    if pattern and key.startswith("transformer.h."):
        _, _, layer, name = key.split(".", 3)
        kind = pattern[int(layer)]
        if kind == "-":
            name = "linear_fc1.layer_norm_weight" if name == "norm.weight" else "linear_" + name
            return f"decoder.layers.{layer}.mlp.{name}"
        if kind == "*":
            name = "linear_qkv.layer_norm_weight" if name == "norm.weight" else "linear_" + name
            return f"decoder.layers.{layer}.self_attention.{name}"
    return (key.replace("transformer.wte.", "embedding.word_embeddings.")
               .replace("transformer.h.", "decoder.layers.")
               .replace("transformer.ln_f.", "decoder.final_norm.")
               .replace("lm_head.", "output_layer.")
               .replace(".mixer.conv.", ".mixer.conv1d.")
               .replace(".mixer.norm_weight", ".mixer.norm.weight"))


def load_nvidia_model(path, device, block_size, *, hybrid=False):
    """Load the SHA-verified, unsharded NVIDIA .pt. Use device='meta' for shape checks."""
    ignored = ("megatron.core.enums.ModelType", "numpy.core.multiarray._reconstruct", "numpy.ndarray", "numpy.dtype")
    location = "meta" if torch.device(device).type == "meta" else "cpu"
    allowed = [argparse.Namespace, *((_UnusedMetadata, name) for name in ignored)]
    if hybrid:
        allowed.append(io.BytesIO)
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location=location, weights_only=True, mmap=True)
    with torch.device("meta"):
        model = (HybridLM(HybridConfig(block_size)) if hybrid
                 else MambaLM(NvidiaConfig(block_size), block_class=NvidiaBlock))
    pattern = model.config.pattern if hybrid else ""
    keys = {_megatron_key(key, pattern): key for key in model.state_dict()}
    state = checkpoint["model"]
    if hybrid:
        # Ignore only Transformer Engine's opaque FP8 training metadata. Never unpickle its contents.
        for name in keys:
            if ".linear_" in name and name.endswith(".weight"):
                extra = name.removesuffix("weight") + "_extra_state"
                if not isinstance(state.pop(extra, None), io.BytesIO):
                    raise ValueError(f"Unexpected NVIDIA Hybrid metadata: {extra}")
    if state.keys() != keys.keys():
        raise ValueError(f"Unexpected NVIDIA Mamba-2 checkpoint layout: {state.keys() ^ keys.keys()}")
    if any(not torch.is_tensor(tensor) or tensor.dtype != torch.bfloat16 for tensor in state.values()):
        raise ValueError("Expected NVIDIA's BF16 tensors")
    model.load_state_dict({key: state[src] for src, key in keys.items()}, assign=True, strict=True)
    return model.to(device=device).eval()
