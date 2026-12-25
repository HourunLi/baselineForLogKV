"""Select a backend before any checkpoint or live Infini state is modified."""
import os

import torch
import torch.distributed as dist

from .segment import attend


def compare(got, ref, label):
    if got.dtype != ref.dtype or got.shape != ref.shape:
        raise ValueError(f"{label}: shape or dtype mismatch")
    error = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    limit = 3e-3 if got.dtype == torch.bfloat16 else 3e-4
    if not error <= limit:
        raise ValueError(f"{label}: relative L2 {error.item():.3g} exceeds {limit}")


def sample(device, n, groups, rng, *, training):
    def rand(*shape):
        return torch.randn(*shape, generator=rng, device=device)

    heads = groups * 4
    q, k, v = [rand(1, n, h, 128).transpose(1, 2) for h in (heads, groups, groups)]
    if not training:
        q, k = q.bfloat16(), k.bfloat16()
    phase = rand(1, n, 128)
    m = rand(1, groups, 128, 128)
    z = rand(1, groups, 128, 1).abs()
    return (q, k, v.bfloat16(), phase.cos().bfloat16(), phase.sin().bfloat16(), m, z, rand(heads))


@torch.inference_mode(False)
def check(device, groups=8):
    """Compare actual SDPA, FP32 state writes, six input gradients and cached decode."""
    rng = torch.Generator(device=device).manual_seed(537)
    n = 32
    with torch.enable_grad():
        args = sample(device, n, groups, rng, training=True)
        inputs = tuple(args[i].requires_grad_() for i in (0, 1, 2, 5, 6, 7))
        grads = [torch.randn(x.shape, device=device, dtype=dtype, generator=rng)
                 for x, dtype in ((args[0], torch.bfloat16), (args[5], torch.float32), (args[6], torch.float32))]

        def train(fused):
            with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
                result = attend(*args, segment=n, cached=False, dtype=torch.bfloat16, fused=fused)
            return (*result, *torch.autograd.grad(result, inputs, grads))

        for name, a, b in zip(("Y", "M", "z", "dQ", "dK", "dV", "dM", "dz", "dgate"),
                              train(True), train(False), strict=True):
            compare(a, b, name)

    with torch.no_grad():
        q, k, v, cos, sin, m, z, gate = sample(device, n, groups, rng, training=False)
        left, right = (m.clone(), z.clone()), (m, z)
        for start, stop in ((0, n-1), (n-1, n)):
            part = q[:, :, start:stop], k[:, :, :stop], v[:, :, :stop], cos[:, :stop], sin[:, :stop]
            a = attend(*part, *left, gate, segment=n, cached=True, dtype=q.dtype, fused=True)
            b = attend(*part, *right, gate, segment=n, cached=True, dtype=q.dtype, fused=False)
            for name, x, y in zip(("prefill" if not start else "decode", "M", "z"), a, b, strict=True):
                compare(x, y, name)


def prepare(model, device):
    device = torch.device(device)
    mode = os.getenv("INFINI_TRITON", "auto")
    if mode not in ("0", "1", "auto"):
        raise ValueError("INFINI_TRITON must be auto, 0 or 1")
    status = "disabled"
    if mode != "0":
        try:
            if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("Infini Triton requires SM80 CUDA")
            cfg = model.config
            if not cfg.infini_pre_rope or (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) != (32, 8, 128):
                raise RuntimeError("expected pre-RoPE Infini 8B geometry")
            import triton
            with torch.cuda.device(device):
                check(device)
            status = f"triton-{triton.__version__}"
        except Exception as exc:
            status = f"{type(exc).__name__}: {exc}"
    # Decide on all ranks together. Never replay a failed operation on a live cache.
    results = [(mode, status)]
    if dist.is_initialized():
        results = [None] * dist.get_world_size()
        dist.all_gather_object(results, (mode, status))
    use = status.startswith("triton-") and len(set(results)) == 1
    if not use:
        message = "PyTorch path: " + " | ".join(dict.fromkeys(s for _, s in results))
        if any(m == "1" for m, _ in results):
            raise RuntimeError(message)
        status = "torch"
    else:
        message = f"{status} SM80 self-check passed (forward/backward, prefill, decode)"
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[Infini] {message}", flush=True)
    for layer in model.model.layers:
        layer.fused = use
    model.attention_backend = status
    return status
