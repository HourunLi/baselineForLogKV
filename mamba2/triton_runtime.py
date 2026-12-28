"""Check the optional SM80 evaluation path on private tensors before real cache use."""
import os

import torch
import torch.distributed as dist
from torch.nn import functional as F

from mamba_model import ssd_scan


def reference(x, b, c, dt, a, state, z, d, weight):
    """Original NVIDIA rounding boundaries, including the in-place cache copy."""
    x = x.float()
    y, final = ssd_scan(x, b, c, dt, a, state)
    state.copy_(final)
    y = (y + x * d[None, :, None, None]).transpose(1, 2).reshape_as(z).bfloat16()
    gated = (y.float() * F.silu(z.float())).unflatten(-1, (-1, 1024))
    gated = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + 1.e-5)
    return (gated.reshape_as(z) * weight).bfloat16()


def sample(device, groups, length, generator):
    def rand(*shape):
        return torch.randn(*shape, device=device, generator=generator)

    h = groups * 16
    # Same channel-major convolution and strided z, dt layouts as the NVIDIA adapter.
    xbc = rand(1, h * 64 + groups * 256, length).bfloat16().transpose(1, 2)
    x, b, c = xbc.split([h * 64, groups * 128, groups * 128], dim=-1)
    x = x.unflatten(-1, (h, 64)).transpose(1, 2)
    b, c = (t.unflatten(-1, (groups, 128)).transpose(1, 2) for t in (b, c))
    proj = rand(1, length, h * 64 + xbc.size(2) + h).bfloat16()
    z, _, dt = proj.split([h * 64, xbc.size(2), h], dim=-1)
    dt = F.softplus(dt.float() - 4).transpose(1, 2)
    a = -torch.linspace(.02, 12., h, device=device)
    state = rand(1, h, 128, 64) * .02
    return x, b, c, dt, a, state, z, rand(h).bfloat16(), rand(h * 64).bfloat16()


def compare(got, expected, label):
    if got.dtype != expected.dtype or got.shape != expected.shape:
        raise ValueError(f"{label}: output layout or dtype changed")
    error = (got.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
    limit = 3.e-3 if expected.dtype == torch.bfloat16 else 2.e-4
    if not error <= limit:
        raise ValueError(f"{label}: relative L2 {error.item():.3g} exceeds {limit}")
    return error.item()


@torch.no_grad()
def check(device, groups=8, length=513):
    from triton_ssd import mix

    rng = torch.Generator(device=device).manual_seed(327)
    args = sample(device, groups, length, rng)
    state = args[5]
    ref_state = state.clone()
    for label, values in (("prefill", args), ("decode", sample(device, groups, 1, rng))):
        x, b, c, dt, a, _, z, d, w = values
        expected = reference(x, b, c, dt, a, ref_state, z, d, w)
        actual = mix(x, b, c, dt, a, state, z, d, w)
        compare(actual, expected, label)
        compare(state, ref_state, f"{label} state")


def prepare(model, device, group=None):
    """One choice for all workers. Never retry an in-flight update of a live state."""
    mode = os.getenv("MAMBA2_TRITON", "auto")
    if mode not in ("auto", "0", "1"):
        raise ValueError("MAMBA2_TRITON must be auto, 0 or 1")
    device = torch.device(device)
    status = "disabled"
    if mode != "0":
        try:
            if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("NVIDIA Mamba2 Triton requires SM80 CUDA")
            cfg = model.config
            if (cfg.mamba_inner, cfg.mamba_groups, cfg.mamba_head_dim, cfg.mamba_state_dim) != (8192, 8, 64, 128):
                raise RuntimeError("expected NVIDIA 8B geometry")
            import triton
            with torch.cuda.device(device):
                check(device)
            status = f"triton-{triton.__version__}"
        except Exception as error:
            status = f"{type(error).__name__}: {error}"
    results = [(mode, status)]
    if dist.is_initialized():
        results = [None] * dist.get_world_size(group)
        dist.all_gather_object(results, (mode, status), group=group)
    use = status.startswith("triton-") and len(set(results)) == 1
    if use:
        message = f"{status} SM80 self-check passed (prefill, decode, FP32 state)"
    else:
        message = "PyTorch path: " + " | ".join(dict.fromkeys(s for _, s in results))
        if any(m == "1" for m, _ in results):
            raise RuntimeError(message)
        status = "torch"
    for block in model.transformer.h:
        if hasattr(block, "mixer"):
            block.mixer.use_triton = use
    if not dist.is_initialized() or dist.get_rank(group) == 0:
        print(f"[NVIDIA Mamba2] {message}", flush=True)
    return status
