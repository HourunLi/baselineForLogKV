#!/usr/bin/env bash
# Run next to majob.sh in log-linear-attention, once per node.
# Diagnostic only: real Qwen3-8B and ProLong, three in-memory align4k updates.
# No checkpoint, resume, validation, or export. No added per-layer CUDA synchronization.
set -eo pipefail
source "$(dirname "$0")/scripts/node_pycache.sh"
cd "$(dirname "$0")"
set -u
first3_usage() {
    echo "Usage: bash lla_first3.sh [socket|socket-hybrid|ib-no-ece|ib-no-runtime-connect|ib-no-ro-no-runtime|ib-no-gdr]" >&2
    exit 2
}
if [[ ${1:-} == --worker ]]; then
    [[ $# == 2 ]] || first3_usage
    mode=$2
else
    [[ $# -le 1 ]] || first3_usage
    mode=${1-socket}
fi
case "$mode" in
    socket|socket-hybrid) export NCCL_IB_DISABLE=1 NCCL_NET=Socket ;;
    ib-no-ece|ib-no-runtime-connect|ib-no-ro-no-runtime|ib-no-gdr)
        export NCCL_IB_DISABLE=0 NCCL_NET=IB NCCL_IB_TIMEOUT=20 NCCL_NET_GDR_LEVEL=2
        export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET,ENV}
        if [[ $mode == ib-no-ece ]]; then
            export NCCL_IB_ECE_ENABLE=0 NCCL_RUNTIME_CONNECT=1
        else
            export NCCL_IB_ECE_ENABLE=1 NCCL_RUNTIME_CONNECT=0
        fi
        if [[ $mode == ib-no-ro-no-runtime || $mode == ib-no-gdr ]]; then
            export NCCL_IB_PCI_RELAXED_ORDERING=0
        fi
        if [[ $mode == ib-no-gdr ]]; then
            export NCCL_NET_GDR_LEVEL=LOC NCCL_NET_GDR_READ=0 NCCL_NET_GDR_C2C=0
        fi
        ;;
    *) first3_usage ;;
esac
py=${LLA_TRAIN_PYTHON:-python}
if [[ -z ${LLA_TRAIN_PYTHON:-} && -d /home/ma-user/anaconda3 ]]; then
    py=/home/ma-user/anaconda3/envs/torch218/bin/python
fi
command -v "$py" >/dev/null || { echo "Training interpreter unavailable: $py" >&2; exit 1; }
if [[ ${1:-} != --worker ]]; then echo "Training Python: $(command -v "$py")" >&2; fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false LITDATA_DISABLE_VERSION_CHECK=1
export PATH="/usr/local/cuda-12.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_NVLS_ENABLE=0 NCCL_NET_PLUGIN=none NCCL_MIN_NCHANNELS=4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NCCL_DEBUG=${NCCL_DEBUG:-INFO} NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET}
export TORCH_NCCL_TRACE_BUFFER_SIZE=2048 TORCH_NCCL_DUMP_ON_TIMEOUT=1 PYTHONFAULTHANDLER=1

if [[ ${1:-} != --worker ]]; then
    gpus=${GPUS_PER_NODE:-${MA_NUM_GPUS:-$("$py" -c 'import torch; print(torch.cuda.device_count())')}}
    nodes=${MA_NUM_HOSTS:-1}
    host=${MASTER_ADDR:-localhost}
    if [[ -n ${MA_VJ_NAME:-} ]]; then host="${MA_VJ_NAME}-${MA_TASK_NAME}-${MA_MASTER_INDEX:-0}.${MA_VJ_NAME}"; fi
    if [[ ! $gpus =~ ^[1-9][0-9]*$ || ( $nodes != 1 && $host == localhost ) ]]; then
        echo "Check MA_NUM_GPUS, MA_NUM_HOSTS and MASTER_ADDR" >&2
        exit 2
    fi
    exec "$py" -m torch.distributed.run --nnodes "$nodes" --nproc_per_node "$gpus" \
        --node_rank "${VC_TASK_INDEX:-${NODE_RANK:-0}}" --master_addr "$host" --master_port "${MASTER_PORT:-6000}" \
        --no-python bash "$PWD/lla_first3.sh" --worker "$mode"
fi

exec "$py" -u - "$mode" <<'PY'
import faulthandler
import gc
import os
import resource
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.fsdp import ShardingStrategy
import yaml

from lla_bench import train_v2 as train
from lla_bench.triton_runtime import prepare


def hybrid_groups(group):
    world, rank = dist.get_world_size(), dist.get_rank()
    with train._preflight_step("hybrid topology", group):
        local = os.getenv("LOCAL_WORLD_SIZE")
        reference = train.primary_value(local, group)
        if not local or local != reference:
            raise ValueError(f"LOCAL_WORLD_SIZE mismatch: rank 0 {reference}, local {local}")
        width = int(local)
        if width < 2 or width >= world or world % width:
            raise ValueError(f"HYBRID_SHARD requires multiple equal nodes: world={world} LOCAL_WORLD_SIZE={width}")
        if int(os.environ["LOCAL_RANK"]) != rank % width:
            raise ValueError(f"LOCAL_RANK inconsistent with rank={rank} LOCAL_WORLD_SIZE={width}")
    rows = [list(range(i, i + width)) for i in range(0, world, width)]
    cols = [list(range(i, world, width)) for i in range(width)]
    shard, _ = dist.new_subgroups_by_enumeration(rows)
    replica, _ = dist.new_subgroups_by_enumeration(cols)
    return shard, replica


def hybrid_update(model, optimizer, cfg, spec, step, total, replicas):
    summed = train.summed

    def reduce_stats(stats):
        if stats.shape != (2,):
            raise ValueError("expected train.update statistics [loss, squared gradient norm]")
        stats = summed(stats)
        # Only the sharded gradients repeat across nodes. Loss covers distinct examples.
        stats[1].div_(replicas)
        return stats

    with patch.object(train, "summed", reduce_stats):
        return train.update(model, optimizer, cfg, spec, step, total)


def run_three(cfg, base, cache, device, group, *, formal=True, mode="socket"):
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    gpu = device.type == "cuda"
    tag = f"[first3 {socket.gethostname()} rank={rank}/{world}]"

    def mark(msg):
        print(f"{tag} {msg}", flush=True)

    train.preflight(cfg, base, cache, world, rank, formal=formal, group=group)
    if gpu:
        with train._preflight_step("GPU", group):
            torch.cuda.set_device(device)
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("V2 requires BF16 CUDA workers")
            torch.backends.cuda.enable_math_sdp(False)
        backend = prepare(device, group=group)
        mark(f"backend={backend} gpu={torch.cuda.get_device_name(device)}")
    groups = hybrid_groups(group) if mode == "socket-hybrid" else None
    if groups:
        shard, replica = groups
        mark(f"HYBRID_SHARD shard={dist.get_process_group_ranks(shard)} "
             f"replicate={dist.get_process_group_ranks(replica)}")
    torch.manual_seed(cfg["seed"])
    with train._preflight_step("load_teacher", group):
        teacher = train.load_teacher(base, device=device) if gpu else train.load_teacher(base).float()

    mark("convert teacher and wrap independent FSDP mixers")
    student = train.convert(teacher, cfg["context_length"], v2=True, borrow_frozen=True).requires_grad_(False)
    layers = student.backbone.layers
    for layer in layers:
        if groups:
            layer.mixer = train.FSDP(layer.mixer.float().requires_grad_(True), device_id=device,
                                     use_orig_params=True, limit_all_gathers=True, process_group=groups,
                                     sharding_strategy=ShardingStrategy.HYBRID_SHARD)
        else:
            layer.mixer = train.wrap(layer.mixer, device, world)
    model = torch.nn.ModuleList([layer.mixer for layer in layers])
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    name = "align4k"
    spec = cfg["stages"][name]
    accumulation = spec["global_batch_size"] // world
    optimizer = train.build_optimizer(model, cfg, True, device)
    model.train()
    batches = train.v2_data.batches(cache, cfg, name, rank, world)

    # These markers describe the host's progress, not GPU completion.
    def position(i):
        def before(module, args):
            if step == 1 and micro == 1:
                mark(f"step=1 entering mixer={i}/{len(model)}")
        return before

    for i, mixer in enumerate(model, 1):
        if i == 1 or i % 6 == 0:
            mixer.register_forward_pre_hook(position(i))
    optimizer.register_step_pre_hook(lambda *args: mark(f"step={step} entering AdamW"))
    mark(f"layers={len(model)} window={spec['window']} accumulation={accumulation}")
    for step in range(1, 4):
        started = time.monotonic()
        total = torch.zeros((), device=device)
        for micro in range(1, accumulation + 1):
            mark(f"step={step} micro={micro} reading ProLong")
            batch = next(batches)
            if batch.shape != (1, spec["window"] + 1):
                raise ValueError(f"invalid batch shape {batch.shape}")
            mark(f"step={step} micro={micro} entering alignment")
            total += train.microstep(name, spec, model, teacher, batch.to(device), accumulation)
        mark(f"step={step} reducing loss and gradients")
        if groups:
            loss, norm = hybrid_update(model, optimizer, cfg, spec, step, total, dist.get_world_size(replica))
        else:
            loss, norm = train.update(model, optimizer, cfg, spec, step, total)
        host_seconds = time.monotonic() - started
        if step == 1:
            mark("step=1 entering resource all-reduce")
            peaks = train.resources(device)
            if rank == 0:
                mark(train.memory_line(peaks))
        mark(f"step={step} returned loss={loss:.6f} grad={norm:.5g} host_seconds={host_seconds:.3f}")
    if gpu:
        torch.cuda.synchronize(device)
    if dist.is_initialized():
        dist.barrier(group=group)
    mark("PASS 3 align4k updates, no checkpoint written")


if __name__ == "__main__":
    mode = sys.argv[1]
    nccl = torch.cuda.nccl.version()
    expected = dict(NCCL_NET_PLUGIN="none", NCCL_NVLS_ENABLE="0", NCCL_MIN_NCHANNELS="4")
    if mode in ("socket", "socket-hybrid"):
        expected.update(NCCL_IB_DISABLE="1", NCCL_NET="Socket")
    else:
        ece, runtime = {"ib-no-ece": ("0", "1"), "ib-no-runtime-connect": ("1", "0"),
                        "ib-no-ro-no-runtime": ("1", "0"), "ib-no-gdr": ("1", "0")}[mode]
        expected.update(NCCL_IB_DISABLE="0", NCCL_NET="IB", NCCL_IB_TIMEOUT="20", NCCL_NET_GDR_LEVEL="2",
                        NCCL_IB_ECE_ENABLE=ece, NCCL_RUNTIME_CONNECT=runtime)
        if mode in ("ib-no-ro-no-runtime", "ib-no-gdr"):
            expected["NCCL_IB_PCI_RELAXED_ORDERING"] = "0"
        if mode == "ib-no-gdr":
            expected.update(NCCL_NET_GDR_LEVEL="LOC", NCCL_NET_GDR_READ="0", NCCL_NET_GDR_C2C="0")
    switches = ("NCCL_IB_DISABLE", "NCCL_NET", "NCCL_IB_ECE_ENABLE", "NCCL_RUNTIME_CONNECT",
                "NCCL_CUMEM_ENABLE", "NCCL_IB_PCI_RELAXED_ORDERING",
                "NCCL_NET_GDR_LEVEL", "NCCL_NET_GDR_READ", "NCCL_NET_GDR_C2C")
    settings = " ".join(f"{key}={os.getenv(key, 'unset')}" for key in switches)
    limits = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    soft, hard = ("unlimited" if n == resource.RLIM_INFINITY else f"{n}B" for n in limits)
    note = " (finite memlock may limit RDMA registration)" if limits[0] != resource.RLIM_INFINITY else ""
    print(f"[first3 {socket.gethostname()} rank={os.environ['RANK']}/{os.environ['WORLD_SIZE']}] "
          f"start world={os.environ['WORLD_SIZE']} {settings} mode={mode} pid={os.getpid()} nccl_build={nccl} "
          f"memlock_soft={soft} memlock_hard={hard}{note}", flush=True)
    for key, value in expected.items():
        if os.getenv(key) != value:
            raise RuntimeError(f"{mode} requires {key}={value}")
    if mode not in ("socket", "socket-hybrid") and nccl[:2] < (2, 23):
        raise RuntimeError("The IB comparison requires PyTorch built with NCCL >= 2.23 for NCCL_IB_ECE_ENABLE")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    timeout = timedelta(minutes=15)
    dist.init_process_group("nccl", timeout=timeout)
    try:
        group = dist.new_group(backend="gloo", timeout=timeout)
        with train._preflight_step("config", group):
            reference = train.primary_value((mode, nccl), group)
            if (mode, nccl) != reference:
                raise ValueError(f"mode/NCCL build version mismatch: rank 0 {reference}, local {(mode, nccl)}")
            cfg = yaml.safe_load(Path("configs/lla_8b_v2_train.yaml").read_text())
            train.budget.verify_v2_recipe(cfg)
            base = Path(os.getenv("LLA_QWEN_BASE") or cfg["base"])
            data = Path(os.getenv("LLA_PROLONG_CACHE_ROOT") or os.getenv("LLA_PROLONG_DATA") or cfg["prolong"])
            cache = data / train.prolong.cache_name(base, cfg["context_length"])
        faulthandler.dump_traceback_later(300, repeat=True)
        run_three(cfg, base, cache, device, group, mode=mode)
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()
PY
