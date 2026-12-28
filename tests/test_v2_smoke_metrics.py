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
        output = io.StringIO()
        rows = []
        for step, seconds in enumerate(((9, 1, 6), (8, 2, 3))[rank], 1):
            started = v2_smoke.start(device, dist.group.WORLD, step)
            with (
                redirect_stdout(output),
                patch.object(v2_smoke.time, "monotonic_ns", return_value=started + seconds * 10**9),
                patch.object(v2_smoke, "_cgroup_current", return_value=(4 - step) * 2**30 if rank else -1),
            ):
                v2_smoke.finish(started, device, dist.group.WORLD, "kd", dict(global_batch_size=4, window=32),
                                1., 2., step, rows)
        if rank:
            assert output.getvalue() == ""
        else:
            first, second, third, summary = output.getvalue().splitlines()
            assert "step=1 " in first and "step=2 " in second and "step=3 " in third
            assert "tokens=128 max_rank_seconds=2.000000 global_tok_s=64.0" in second
            assert "rank0_cgroup_current=n/a" in third and "max_rank_cgroup_current=1.000GiB" in third
            assert "rank0_rss=" in third and "max_rank_peak_rss=" in third and "allocated" not in third
            assert summary.startswith("[smoke-summary] stage=kd steps=2-3 tokens=256 ")
            assert "mean_max_rank_seconds=4.000000 global_tok_s=32.0" in summary
            assert "max_rank_cgroup_current=2.000GiB" in summary and "peak_rss" not in summary
    finally:
        dist.destroy_process_group()


def test_smoke_slowest_rank(tmp_path):
    torch.multiprocessing.spawn(_measure, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_smoke_cuda_peaks(monkeypatch, capsys):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: events.append("reset"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    device = torch.device("cuda")
    rows = []
    for step, allocated in enumerate((8, 3, 2), 1):
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: allocated * 2**30)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: (step + 3) * 2**30)
        started = v2_smoke.start(device, None, step)
        v2_smoke.finish(started, device, None, "kd", dict(global_batch_size=4, window=32), 1., 2., step, rows)
    assert events == ["sync", "sync"] + ["sync", "reset", "sync"] * 2
    summary = capsys.readouterr().out.splitlines()[-1]
    assert "max_rank_peak_allocated=3.000GiB" in summary and "max_rank_peak_reserved=6.000GiB" in summary
