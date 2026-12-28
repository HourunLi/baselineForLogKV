"""Three synchronized optimizer steps per V2 stage, including batch loading."""
import resource
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.distributed as dist


def start(device, group, step):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        if step > 1:  # Step 1 includes the KD rewrap peak.
            torch.cuda.reset_peak_memory_stats(device)
    if dist.is_initialized():
        dist.barrier(group=group)
    return time.monotonic_ns()


def _cgroup_current():
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return int(Path(path).read_text())
        except (OSError, ValueError):
            continue
    return -1  # MAX ignores unavailable samples.


def _memory(scope, samples):
    return " ".join(
        f"{scope}_{key}=" + (f"{value / 2**30:.3f}GiB" if value >= 0 else "n/a")
        for key, value in samples.items()
    )


def finish(started, device, group, name, spec, loss, norm, step, rows):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ns = time.monotonic_ns() - started
    local = dict(rss=psutil.Process().memory_info().rss,
                 peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                 cgroup_current=_cgroup_current())
    metrics = local.copy()
    if device.type == "cuda":
        metrics.update(peak_allocated=torch.cuda.max_memory_allocated(device),
                       peak_reserved=torch.cuda.max_memory_reserved(device))
    if dist.is_initialized():
        stats = torch.tensor([elapsed_ns, *metrics.values()], dtype=torch.int64, device="cpu")
        dist.reduce(stats, dst=0, op=dist.ReduceOp.MAX, group=group)
        if dist.get_rank() != 0:
            return
        elapsed_ns, *values = stats.tolist()
        metrics = dict(zip(metrics, values))

    seconds = elapsed_ns / 1e9
    tokens = spec["global_batch_size"] * spec["window"]
    print(f"[smoke] stage={name} step={step} loss={loss:.6f} grad={norm:.5g} tokens={tokens} "
          f"max_rank_seconds={seconds:.6f} global_tok_s={tokens / seconds:.1f} "
          f"{_memory('rank0', local)} {_memory('max_rank', metrics)}", flush=True)

    if step > 1:
        rows.append((seconds, metrics))
    if step == 3:
        total = sum(duration for duration, _ in rows)
        maxima = {key: max(row[key] for _, row in rows) for key in metrics if key != "peak_rss"}
        print(f"[smoke-summary] stage={name} steps=2-3 tokens={2 * tokens} "
              f"mean_max_rank_seconds={total / 2:.6f} global_tok_s={2 * tokens / total:.1f} "
              f"{_memory('max_rank', maxima)}", flush=True)
