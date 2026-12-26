"""Compare NVIDIA 8B SSD and gated RMSNorm on a single SM80 GPU without model files."""
import argparse
from statistics import median
from time import perf_counter

import torch

from triton_runtime import check, compare, reference, sample


def measure(fn, args, repeat, loops):
    state = args[5]
    initial = state.clone()
    fn(*args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeat):
        state.copy_(initial)
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(loops):
            fn(*args)
        torch.cuda.synchronize()
        times.append(1.e3 * (perf_counter() - start) / loops)
    state.copy_(initial)
    return median(times), torch.cuda.max_memory_allocated() / 2**20


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        parser.error("requires SM80 CUDA")
    import triton
    from triton_ssd import mix
    device = torch.device("cuda", torch.cuda.current_device())
    check(device)
    print(f"{torch.cuda.get_device_name()} torch={torch.__version__} triton={triton.__version__} self-check PASS")
    rng = torch.Generator(device=device).manual_seed(227)
    for mode, length, loops in (("prefill", 2048, 1), ("decode", 1, 32)):
        values = sample(device, 8, length, rng)
        initial = values[5].clone()
        other = (*values[:5], initial.clone(), *values[6:])
        max_err = 0.
        for _ in range(loops):
            max_err = max(max_err, compare(mix(*values), reference(*other), mode))
        state_err = compare(values[5], other[5], "FP32 state")
        del other
        values[5].copy_(initial)
        base, base_mem = measure(reference, values, args.repeat, loops)
        fast, fast_mem = measure(mix, values, args.repeat, loops)
        print(f"{mode} PASS output_rel_L2={max_err:.3g} state_rel_L2={state_err:.3g} "
              f"torch={base:.3f}ms/{base_mem:.1f}MiB triton={fast:.3f}ms/{fast_mem:.1f}MiB "
              f"speedup={base/fast:.3f}x", flush=True)


if __name__ == "__main__":
    main()
