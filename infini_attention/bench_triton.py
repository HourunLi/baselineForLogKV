"""Single-layer pre-RoPE Infini attention timing on one A800. No weights or data needed."""
import argparse
from statistics import median
from time import perf_counter

import torch
from torch.utils.checkpoint import checkpoint

from .segment import attend
from .triton_runtime import check, compare, sample


def operations(device, groups=8, n=2048):
    rng = torch.Generator(device=device).manual_seed(311)
    train_args = sample(device, n, groups, rng, training=True)
    inputs = tuple(train_args[i].requires_grad_() for i in (0, 1, 2, 5, 6, 7))
    grads = [torch.randn(x.shape, generator=rng, device=device, dtype=dtype) for x, dtype in
             ((train_args[0], torch.bfloat16), (train_args[5], torch.float32), (train_args[6], torch.float32))]

    def train(fused):
        with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
            outputs = checkpoint(attend, *train_args, segment=n, cached=False, dtype=torch.bfloat16,
                                 fused=fused, use_reentrant=False, preserve_rng_state=False)
        return (*outputs, *torch.autograd.grad(outputs, inputs, grads))

    yield "train_fwd_bwd", train
    q, k, v, cos, sin, m, z, gate = sample(device, n, groups, rng, training=False)
    # Reuse the same history for every call. Out-of-place writes keep inputs pristine.
    @torch.no_grad()
    def prefill(fused):
        return attend(q, k, v, cos, sin, m, z, gate, segment=n, cached=False, dtype=q.dtype, fused=fused)

    @torch.no_grad()
    def decode(fused):
        return attend(q[:, :, -2:-1], k[:, :, :-1], v[:, :, :-1], cos[:, :-1], sin[:, :-1], m, z, gate,
                      segment=n, cached=True, dtype=q.dtype, fused=fused)[:1]

    yield "prefill", prefill
    yield "decode", decode


def measure(operation, fused, repeat, loops):
    operation(fused)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeat):
        start = perf_counter()
        for _ in range(loops):
            operation(fused)
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start) / loops)
    return median(times), torch.cuda.max_memory_allocated() / 2**20


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repeat", type=int, default=5)
    args = cli.parse_args()
    if args.repeat < 1:
        cli.error("--repeat must be positive")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        cli.error("requires an SM80 CUDA device")
    import triton
    device = torch.device("cuda", torch.cuda.current_device())
    check(device)
    print(f"{torch.cuda.get_device_name()} torch={torch.__version__} Triton={triton.__version__} self-check PASS")
    for name, operation in operations(device):
        for i, (a, b) in enumerate(zip(operation(True), operation(False), strict=True)):
            compare(a, b, f"{name} result {i}")
        del a, b
        loops = 32 if name == "decode" else 1
        base, mem = measure(operation, False, args.repeat, loops)
        fast, peak = measure(operation, True, args.repeat, loops)
        print(f"{name} PASS torch={base:.3f}ms/{mem:.1f}MiB triton={fast:.3f}ms/{peak:.1f}MiB "
              f"speedup={base/fast:.3f}x", flush=True)


if __name__ == "__main__":
    main()
