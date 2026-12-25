"""Single-layer V2 operator comparison, no checkpoint or training data required."""
import argparse
from statistics import median
from time import perf_counter

import torch

from .recurrence import MatrixCache, _run
from .triton_runtime import _compare, prepare


def _operations(inputs, dy):
    q, k, v, g, lam = inputs
    length = v.size(2)
    cache = MatrixCache(1, v.size(1), 128, 128, length + 32, v.device)
    # Append the extrapolated level used after position 32K.
    token = [x[:, :, :1] for x in inputs]
    if length == 32768:
        token[-1] = torch.cat((token[-1], token[-1][..., -1:]), -1)

    def train(fused):
        y = _run(q, k, v, g, lam, None, 128, True, fused)
        return (y.detach(), *torch.autograd.grad(y, inputs, dy))

    @torch.no_grad()
    def prefill(fused):
        cache.reset()
        return (_run(*inputs, cache, 128, True, fused),)

    @torch.no_grad()
    def decode(fused):
        # Start at the same power-of-two prefix each time. Its sole occupied
        # level is restored outside the loop, without replaying the prefill.
        cache.count = length
        cache.states[length.bit_length() - 1].copy_(prefix)
        return tuple(_run(*token, cache, 128, True, fused) for _ in range(32))

    yield "train_fwd_bwd", train, length
    yield "prefill", prefill, length
    prefix = cache.states[length.bit_length() - 1].clone()
    yield "decode", decode, 32


def _measure(op, fused, repeat):
    op(fused)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeat):
        start = perf_counter()
        op(fused)
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    return median(times), torch.cuda.max_memory_allocated() / 2**30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, choices=[4096, 8192, 16384, 32768], default=32768)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    device = torch.device("cuda", 0)
    if not torch.cuda.is_available() or prepare(device) == "torch":
        parser.error("SM80 Triton preflight required")
    rng = torch.Generator(device=device).manual_seed(327)
    def sample(heads, *dims):
        return torch.randn(1, args.length, heads, *dims, device=device, generator=rng).transpose(1, 2)
    q, k = [(sample(8, 128) * .1).bfloat16() for _ in range(2)]
    inputs = [x.requires_grad_() for x in (q, k, sample(32, 128), -sample(32).abs() * .002, sample(32, 16).abs())]
    for label, op, tokens in _operations(inputs, sample(32, 128)):
        for i, (ref, got) in enumerate(zip(op(False), op(True), strict=True)):
            _compare(got, ref, f"{label} output {i}")
        del ref, got
        base, base_peak = _measure(op, False, args.repeat)
        fast, fast_peak = _measure(op, True, args.repeat)
        print(f"{label} PASS T={tokens} torch={base*1e3:.3f}ms/{base_peak:.2f}GiB "
              f"triton={fast*1e3:.3f}ms/{fast_peak:.2f}GiB speedup={base/fast:.3f}x", flush=True)


if __name__ == "__main__":
    main()
