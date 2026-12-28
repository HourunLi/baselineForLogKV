"""A800 V2 kernel selection. Test on private tensors before any job state can be updated."""
import os

import torch
import torch.distributed as dist

from .recurrence import MatrixCache, _run


_active = set()


def enabled(device):
    return device in _active


def _compare(actual, reference, label):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError(f"{label}: tensor shape or dtype mismatch")
    a, b = actual.float(), reference.float()
    limit = 3e-3 if actual.dtype == torch.bfloat16 else 2e-4
    relative = (a - b).norm() / b.norm().clamp_min(1e-6)
    if not relative <= limit:
        raise ValueError(f"{label}: relative L2 {relative.item():.4g} exceeds {limit}")


@torch.inference_mode(False)
def check(device, *, heads=32, groups=8):
    """Check the actual local, cross-block and decoder kernels, including all five input gradients."""
    rng = torch.Generator(device=device).manual_seed(325)
    def sample(*shape):
        return torch.randn(*shape, generator=rng, device=device)

    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        n = 512
        q, k = [(sample(1, n, groups, 128) * .1).bfloat16().transpose(1, 2) for _ in range(2)]
        v = sample(1, n, heads, 128).transpose(1, 2)
        g = -sample(1, n, heads).abs().transpose(1, 2) * .002
        lam = sample(1, n, heads, 16).abs().transpose(1, 2)
        inputs = [x.requires_grad_() for x in (q, k, v, g, lam)]
        dout = sample(*v.shape)
        def train(fused):
            y = _run(*inputs, None, 128, True, fused)
            return y, *torch.autograd.grad(y, inputs, dout)

        for tag, ref, test in zip(("Y", "dQ", "dK", "dV", "dg", "dL"), train(False), train(True), strict=True):
            _compare(test, ref, tag)

    with torch.no_grad():
        a, b = (MatrixCache(1, heads, 128, 128, 32768, device) for _ in range(2))
        for start, end in ((0, 511), (511, 512)):
            part = [x[:, :, start:end] for x in inputs]
            ref = _run(*part, a, 128, True, False)
            test = _run(*part, b, 128, True, True)
            _compare(test, ref, "prefill" if start == 0 else "decode")
            if a.count != b.count or b.count != end:
                raise ValueError("cache position mismatch")
            for level in range(end.bit_length()):
                if end & (1 << level):
                    _compare(b.states[level], a.states[level], f"state {level}")


def prepare(device, *, group=None):
    """All workers use one backend. Never retry an in-flight mutable cache operation."""
    device = torch.device(device)
    mode = os.getenv("LLA_TRITON", "auto")
    if mode not in ("0", "1", "auto"):
        raise ValueError("LLA_TRITON expects auto, 0 (PyTorch) or 1 (require Triton)")
    if device.type != "cuda":
        if mode == "1":
            raise RuntimeError("LLA_TRITON=1 requires an A800 / SM80 CUDA worker")
        return "torch"
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    _active.discard(device)
    status = "disabled"
    if mode != "0":
        try:
            if torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("the V2 Triton path targets SM80")
            import triton
            with torch.cuda.device(device):
                check(device)
            status = f"triton-{triton.__version__}"
        except Exception as exc:
            status = f"{type(exc).__name__}: {exc}"
    results = [status]
    if dist.is_initialized():
        results = [None] * dist.get_world_size(group)
        dist.all_gather_object(results, status, group=group)
    if status.startswith("triton-") and len(set(results)) == 1:
        _active.add(device)
        message = f"{status} SM80 self-check passed (forward/backward, prefill, decode)"
    else:
        message = "PyTorch path: " + " | ".join(dict.fromkeys(results))
        if mode == "1":
            raise RuntimeError(message)
        status = "torch"
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[LLA V2] {message}", flush=True)
    return status
