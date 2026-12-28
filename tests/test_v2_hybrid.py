"""Exercise two simulated nodes on four CPU/Gloo workers."""
import os
from itertools import islice

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.distributed.fsdp import ShardingStrategy

from lla_bench import train_v2, v2_checkpoint, v2_data
from lla_bench.student import checkpoint_report
from tests.test_v2_train import fixture


def worker(rank, tmp, config, base, cache):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(tmp / "rendezvous").as_uri(), rank=rank, world_size=4)
    try:
        group = dist.new_group(backend="gloo")

        def run(root, smoke=False):
            train_v2.run(config, base, cache, root, torch.device("cpu"), formal=False, group=group, smoke=smoke)

        os.environ.update(LOCAL_WORLD_SIZE="4", LOCAL_RANK=str(rank), GROUP_RANK="0")
        run(tmp / "full")

        os.environ.update(LOCAL_WORLD_SIZE="2", LOCAL_RANK=str(rank % 2), GROUP_RANK=str(rank // 2))
        root = tmp / "hybrid"
        save = v2_checkpoint.save

        def interrupt(folder, generation, model, optimizer, meta, *args, **kwargs):
            save(folder, generation, model, optimizer, meta, *args, **kwargs)
            if meta["stage"] == "kd" and meta["step"] == 2:
                assert model.sharding_strategy == ShardingStrategy.HYBRID_SHARD
                raise InterruptedError

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(v2_checkpoint, "save", interrupt)
            with pytest.raises(InterruptedError):
                run(root)
        run(root)

        microstep, update = train_v2.microstep, train_v2.update
        expected = [(name, batch) for name in config["stages"]
                    for batch in islice(v2_data.batches(cache, config, name, rank, 4), 3)]
        seen, updates = [], []

        def check_batch(name, spec, model, teacher, batch, accumulation):
            assert accumulation == 1
            stage, sample = expected[len(seen)]
            assert name == stage and torch.equal(batch, sample)
            seen.append(name)
            return microstep(name, spec, model, teacher, batch, accumulation)

        def check_update(model, optimizer, config, spec, step, total, replicas):
            assert isinstance(optimizer, torch.optim.AdamW)
            if step > 1:
                assert optimizer.state
                for state in optimizer.state.values():
                    assert state["step"].item() == step - 1
                    assert "exp_avg" in state and "exp_avg_sq" in state
            result = update(model, optimizer, config, spec, step, total, replicas)
            assert {state["step"].item() for state in optimizer.state.values()} == {step}
            updates.append((seen[-1], step))
            return result

        def timestamps():
            return {p: p.stat().st_mtime_ns for p in [root, *root.rglob("*")]}

        before = timestamps()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(train_v2, "microstep", check_batch)
            patch.setattr(train_v2, "update", check_update)
            patch.setattr(v2_checkpoint, "latest", lambda *args: pytest.fail("smoke read a snapshot"))
            run(root, smoke=True)
        assert updates == [(name, step) for name in config["stages"] for step in (1, 2, 3)]
        assert seen == [name for name, _ in updates]
        assert timestamps() == before
    finally:
        dist.destroy_process_group()


def test_hybrid_resume_and_smoke(tmp_path):
    config, base, cache = fixture(tmp_path, blocks=56)
    config["validation_blocks"] = 4
    for stage in config["stages"].values():
        stage.update(global_batch_size=4, steps=4)
    torch.multiprocessing.spawn(worker, args=(tmp_path, config, base, cache), nprocs=4)
    paths = [tmp_path / name / "cpt" for name in ("full", "hybrid")]
    full, hybrid = [checkpoint_report(path, verify_all=True) for path in paths]
    assert full["runtime"]["fsdp"]["strategy"] == "FULL_SHARD"
    assert hybrid["runtime"]["fsdp"] == dict(strategy="HYBRID_SHARD", shard_size=2, replica_size=2)
    assert hybrid["runtime"]["resume"]["stage"] == "kd"
    assert hybrid["runtime"]["resume"]["step"] == 2
    assert hybrid["data_plan"] == full["data_plan"]
    assert hybrid["total_input_tokens"] == full["total_input_tokens"] == 1664
    for name in config["stages"]:
        expected, actual = full["training_stages"][name], hybrid["training_stages"][name]
        torch.testing.assert_close(actual["validation"], expected["validation"], rtol=1e-5, atol=1e-6)
        assert actual["last_loss"] == pytest.approx(expected["last_loss"], rel=1e-5)
    expected, actual = [load_file(path / "model.safetensors") for path in paths]
    torch.testing.assert_close(actual, expected)
