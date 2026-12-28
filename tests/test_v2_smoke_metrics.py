import io
from contextlib import redirect_stdout
from unittest.mock import patch

import torch
import torch.distributed as dist

from lla_bench import v2_smoke


def _measure(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        device = torch.device("cpu")
        started = v2_smoke.start(device, dist.group.WORLD)
        output = io.StringIO()
        with redirect_stdout(output), patch.object(v2_smoke.time, "monotonic_ns", return_value=started + (rank + 1) * 10**9), \
                patch.object(v2_smoke, "_cgroup_current", return_value=2**30 if rank else -1):
            v2_smoke.finish(started, device, dist.group.WORLD, "kd", dict(global_batch_size=4, window=32), 1., 2.)
        line = output.getvalue()
        if rank:
            assert line == ""
        else:
            assert "tokens=128 max_rank_seconds=2.000000 global_tok_s=64.0" in line
            assert "rank0_cgroup_current=n/a" in line and "max_rank_cgroup_current=1.000GiB" in line
            assert "rank0_rss=" in line and "max_rank_peak_rss=" in line and "allocated" not in line
    finally:
        dist.destroy_process_group()


def test_smoke_slowest_rank(tmp_path):
    torch.multiprocessing.spawn(_measure, args=((tmp_path / "store").as_uri(),), nprocs=2)
