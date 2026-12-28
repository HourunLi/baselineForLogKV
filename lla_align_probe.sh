#!/usr/bin/env bash
# Copy next to majob.sh on log-linear-attention (0945ebd). Run once per node.
# Synthetic inputs only. Does not open a training checkpoint or run an optimizer.
set -eo pipefail
source "$(dirname "$0")/scripts/node_pycache.sh"
cd "$(dirname "$0")"
set -u
py=${LLA_TRAIN_PYTHON:-/home/ma-user/anaconda3/envs/torch218/bin/python}
if [[ -z ${LLA_TRAIN_PYTHON:-} && ! -x $py ]]; then py=python; fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false LITDATA_DISABLE_VERSION_CHECK=1
export PATH="/usr/local/cuda-12.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_NVLS_ENABLE=0 NCCL_NET_PLUGIN=none NCCL_IB_TIMEOUT=20 NCCL_NET_GDR_LEVEL=2 NCCL_MIN_NCHANNELS=4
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
        --no-python bash "$PWD/lla_align_probe.sh" --worker
fi

exec "$py" -u - <<'PY'
import os
import socket
from datetime import timedelta

import torch
import torch.distributed as dist
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM
from lla_bench.student import convert
from lla_bench.train_v2 import microstep, wrap
from lla_bench.triton_runtime import prepare


def probe(device, width, heads, kv_heads, windows):
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    gpu = device.type == "cuda"
    dtype = torch.bfloat16 if gpu else torch.float32
    tag = f"[{socket.gethostname()} rank={rank}]"

    def mark(msg):
        print(f"{tag} {msg}", flush=True)

    def passed(msg):
        if gpu:
            torch.cuda.synchronize(device)
        mark("PASS " + msg)

    mark(f"torch={torch.__version__} transformers={transformers.__version__} world={world} "
         f"LLA_TRITON={os.getenv('LLA_TRITON', 'auto')} NCCL_IB_DISABLE={os.getenv('NCCL_IB_DISABLE','unset')}")
    if gpu:
        torch.cuda.set_device(device)
        torch.backends.cuda.enable_math_sdp(False)
        mark(f"gpu={torch.cuda.get_device_name(device)} cudnn={torch.backends.cudnn.version()}")
    torch.manual_seed(42)
    channels = width + 2 * kv_heads * (width // heads)
    conv = torch.nn.Conv1d(channels, channels, 4, groups=channels, device=device)
    for n in windows:
        mark(f"BEGIN isolated Conv1d T={n}")
        x = torch.randn(1, channels, n + 3, device=device, dtype=dtype, requires_grad=True)
        with torch.autocast(device.type, enabled=gpu, dtype=torch.bfloat16, cache_enabled=False):
            y = conv(x)
        passed(f"Conv1d forward T={n}")
        y.backward(torch.ones_like(y))
        passed(f"Conv1d backward T={n}")
        del x, y
    del conv

    timeout = timedelta(minutes=8)
    mark("BEGIN process groups")
    dist.init_process_group("nccl" if gpu else "gloo", timeout=timeout)
    try:
        group = dist.new_group(backend="gloo", timeout=timeout)
        dist.barrier(group=group)
        passed("Gloo")
        # One FP32 mixer at full size. Exercise the two FSDP collective types.
        count = (60983904 if gpu else 4096) // world
        part = torch.full((count,), float(rank + 1), device=device)
        full = torch.empty(count * world, device=device)
        mark(f"BEGIN {dist.get_backend()} all_gather / reduce_scatter {full.numel()*4/2**20:.1f} MiB")
        for i in range(3):
            dist.all_gather_into_tensor(full, part)
            passed(f"all_gather {i+1}")
            dist.reduce_scatter_tensor(part, full)
            if not part.eq(float((rank+1)*world)).all().item():
                raise RuntimeError("unexpected reduce_scatter result")
            passed(f"reduce_scatter {i+1}")
            part.fill_(float(rank+1))
        del full, part
        mark("BEGIN attention self-check")
        backend = prepare(device, group=group)
        passed("backend=" + backend)
        # Two consecutive teacher hooks exercise the transition between FSDP roots.
        cfg = Qwen3Config(hidden_size=width, intermediate_size=3*width, num_hidden_layers=2,
                          num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=width//heads,
                          max_position_embeddings=32768, vocab_size=128, tie_word_embeddings=False,
                          sliding_window=None, attn_implementation="sdpa")
        torch.manual_seed(42)
        with torch.device(device):
            teacher = Qwen3ForCausalLM(cfg).to(dtype).eval().requires_grad_(False)
        student = convert(teacher, 32768, v2=True, borrow_frozen=True).requires_grad_(False)
        mixers = torch.nn.ModuleList()
        for i, block in enumerate(student.backbone.layers):
            conv = block.mixer.conv1d
            conv.register_forward_pre_hook(lambda m, args, i=i: passed(f"layer={i} before Conv1d"))
            conv.register_forward_hook(lambda m, args, y, i=i: passed(f"layer={i} Conv1d"))
            block.mixer.register_forward_hook(lambda m, args, y, i=i: passed(f"layer={i} mixer forward"))
            block.mixer = wrap(block.mixer, device, world)
            mixers.append(block.mixer)
        torch.manual_seed(100 + rank)
        for n in windows:
            mixers.zero_grad(set_to_none=True)
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
            mark(f"BEGIN align T={n} backend={backend}")
            batch = torch.randint(0, cfg.vocab_size, (1, n+1), device=device)
            loss = microstep("align", {}, mixers, teacher, batch, 1)
            if not torch.isfinite(loss).item():
                raise RuntimeError("non-finite alignment loss")
            if gpu:
                torch.cuda.synchronize(device)
                mark(f"peak_allocated={torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB")
            passed(f"align forward/backward T={n}")
        dist.barrier(group=group)
        passed("ALL synthetic stages")
    finally:
        dist.destroy_process_group()


probe(torch.device("cuda", int(os.environ["LOCAL_RANK"])), 4096, 32, 8, (4096, 16384, 32768))
PY
