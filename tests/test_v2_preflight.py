"""Exercise startup metadata on a separate Gloo group, including a remote failure."""
import os
import subprocess
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from lla_bench import train_v2


@pytest.mark.parametrize("extra", [[], ["--smoke"]])
def test_modelarts_launcher(tmp_path, extra):
    python = tmp_path / "probe"
    python.write_text(
        '#!/bin/bash\n'
        'echo "$NCCL_IB_DISABLE $NCCL_NET $NCCL_NET_PLUGIN $NCCL_IB_TIMEOUT $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS $NUMEXPR_NUM_THREADS"\n'
        'echo "$@"\n'
    )
    python.chmod(0o755)
    env = dict(os.environ, LLA_TRAIN_PYTHON=str(python), GPUS_PER_NODE="8", MA_NUM_HOSTS="4",
               MA_VJ_NAME="", MASTER_ADDR="test-master", NCCL_IB_TIMEOUT="22", OPENBLAS_NUM_THREADS="16",
               NCCL_IB_DISABLE="0", NCCL_NET="IB", NCCL_NET_PLUGIN="external")
    config = "configs/lla_8b_v2_train.yaml"
    limits, args = subprocess.check_output(["bash", "majob.sh", config, *extra], env=env, text=True).splitlines()
    assert limits == "1 Socket none 20 1 1 1 1"
    assert "--nproc_per_node 8 --nnodes 4" in args
    assert args.endswith(" ".join(["-m", "lla_bench.train_v2", "--config", config, *extra]))


def _worker(rank, tmp):
    os.environ["LOCAL_RANK"] = "0"  # Two node leaders.
    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", init_method=(tmp / "init").as_uri(), rank=rank, world_size=2, timeout=timeout)
    try:
        group = dist.new_group(backend="gloo", timeout=timeout)
        config = dict(validation_blocks=2, stages={"align": {"global_batch_size": 2}}, seed=1)
        plan = dict(index_sha256="index", selection_sha256="selection")
        args = config, tmp, tmp, 2, rank
        with (patch.object(train_v2.v2_data, "inspect_cache", return_value=plan) as inspect,
              patch.object(train_v2, "base_identity", return_value={"teacher": "hash"}),
              patch.object(train_v2, "runtime_report", return_value=dict(versions={}, source_sha256={})),
              patch.object(dist, "broadcast_object_list", wraps=dist.broadcast_object_list) as broadcast,
              patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gather):
            result, identity, _ = train_v2.preflight(*args, formal=False, group=group)
            assert result == plan and identity["teacher_sha256"] == {"teacher": "hash"}
            if rank == 1:
                inspect.side_effect = ValueError("bad shard")
            with pytest.raises(RuntimeError, match="rank=1 ValueError: bad shard"):
                train_v2.preflight(*args, formal=False, group=group)
            inspect.side_effect = None
            os.environ["LOCAL_RANK"] = str(rank)
            with patch.dict(os.environ, LOCAL_WORLD_SIZE="2"):
                with pytest.raises(RuntimeError, match="smoke mode"):
                    train_v2.shard_groups(group, smoke=bool(rank))
            with patch.dict(os.environ, LOCAL_WORLD_SIZE=str(2 - rank)):
                with pytest.raises(RuntimeError, match="LOCAL_WORLD_SIZE"):
                    train_v2.shard_groups(group)
            with patch.dict(os.environ, LLA_TRITON=str(rank)):
                with pytest.raises(RuntimeError, match="rank=1 .*environment differs"):
                    train_v2.preflight(*args, formal=False, group=group)
            with patch.object(train_v2.v2_checkpoint, "latest", side_effect=ValueError("broken snapshot")):
                with pytest.raises(RuntimeError, match="rank=0 ValueError: broken snapshot"):
                    train_v2.run(config, tmp, tmp, tmp, torch.device("cpu"), formal=False, group=group)
            with patch.object(train_v2, "load_teacher", side_effect=OSError("missing weight") if rank else None):
                with pytest.raises(RuntimeError, match="rank=1 OSError: missing weight"):
                    train_v2.run(config, tmp, tmp, tmp, torch.device("cpu"), formal=False, group=group)
            for collective in (broadcast, gather):
                assert collective.called and all(call.kwargs["group"] is group for call in collective.call_args_list)
    finally:
        dist.destroy_process_group()


def test_preflight_across_nodes(tmp_path):
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2)
