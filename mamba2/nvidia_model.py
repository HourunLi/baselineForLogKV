"""NVIDIA pure Mamba-2 8B, Megatron-LM df61e60 (Apache-2.0), core/ssm.

The TP=1 release packs [z, x, B, C, dt] in the same order as our SSD mixer.
Reuse its grouped gated RMSNorm and FP32 recurrent state, without the Qwen MLP.
"""
import argparse
from dataclasses import dataclass

import torch
from torch import nn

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


class _UnusedMetadata:
    """Discard Megatron's model-type enum and NumPy RNG state without importing their loaders."""
    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        pass


def _megatron_key(key):
    return (key.replace("transformer.wte.", "embedding.word_embeddings.")
               .replace("transformer.h.", "decoder.layers.")
               .replace("transformer.ln_f.", "decoder.final_norm.")
               .replace("lm_head.", "output_layer.")
               .replace(".mixer.conv.", ".mixer.conv1d.")
               .replace(".mixer.norm_weight", ".mixer.norm.weight"))


def load_nvidia_model(path, device, block_size):
    """Load the SHA-verified, unsharded NVIDIA .pt. Use device='meta' for shape checks."""
    ignored = ("megatron.core.enums.ModelType", "numpy.core.multiarray._reconstruct", "numpy.ndarray", "numpy.dtype")
    location = "meta" if torch.device(device).type == "meta" else "cpu"
    with torch.serialization.safe_globals([argparse.Namespace, *((_UnusedMetadata, name) for name in ignored)]):
        checkpoint = torch.load(path, map_location=location, weights_only=True, mmap=True)
    with torch.device("meta"):
        model = MambaLM(NvidiaConfig(block_size), block_class=NvidiaBlock)
    keys = {_megatron_key(key): key for key in model.state_dict()}
    state = checkpoint["model"]
    if state.keys() != keys.keys():
        raise ValueError(f"Unexpected NVIDIA Mamba-2 checkpoint layout: {state.keys() ^ keys.keys()}")
    if any(tensor.dtype != torch.bfloat16 for tensor in state.values()):
        raise ValueError("Expected NVIDIA's BF16 tensors")
    model.load_state_dict({key: state[src] for src, key in keys.items()}, assign=True, strict=True)
    return model.to(device=device).eval()
