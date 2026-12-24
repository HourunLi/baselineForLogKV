#!/usr/bin/env bash
# Training-platform entry point: run once per node. At 32K (the default) it evaluates the main suite, then
# NIAH; with a 64K / 128K config (context: in the YAML) the long suite, then RULER. A failed stage stops the job.
set -eo pipefail
cd "$(dirname "$0")"
if [[ -f "${1:-}" ]] && grep -Eq '^protocol:[[:space:]]+query_agnostic' "$1"; then
    exec bash kvbench/launch.sh "$@"
fi

usage="Usage: bash majob.sh [configs/qwen3_1.7b_32k_pyramidkv.yaml] [evaluation options, e.g. --limit 4 --output DIR]"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "$usage"
    echo "bash majob.sh configs/niah/qwen1.7b.yaml  # or configs/niah/qwen8b.yaml"
    echo "bash majob.sh niahlogkv [--backend pyramidkv|logkv|dense] [--lengths 32k,...,1m] [--limit N]"
    echo "Runs configs/eval_suites.yaml: main (47 entries), then NIAH (3 entries, 32768 only);"
    echo "a config with context: 64k or 128k runs the long suite (BABILong, long_ppl), then RULER (13 tasks)."
    echo "Default environment: conda torch218; set PYRAMIDKV_PYTHON to use an existing interpreter."
    exit 0
fi
niah_protocol=0
if [[ "${1:-}" == niahlogkv ]]; then
    niah_protocol=1
    shift
fi
CONFIG_FILE=configs/qwen3_1.7b_32k_pyramidkv.yaml
if (( ! niah_protocol )); then
    if [[ $# -gt 0 && "$1" != -* ]]; then
        CONFIG_FILE=$1
        shift
    fi
    [[ -f "$CONFIG_FILE" ]] || { echo "Missing evaluation YAML: $CONFIG_FILE" >&2; exit 2; }
    if grep -Eq '^protocol[[:space:]]*:' "$CONFIG_FILE"; then
        niah_protocol=1
        set -- --config "$CONFIG_FILE" "$@"
    fi
fi
if (( ! niah_protocol )); then
    # The formal protocol fixes tasks, NIAH lengths, window and offline data; only the
    # method, budget, output and a debugging --limit may be chosen here.
    for arg in "$@"; do
        case "$arg" in
            --suite|--suite=*|--tasks|--tasks=*|--eval-suites|--eval-suites=*|--include-path|--include-path=*|\
            --ruler-lengths|--ruler-lengths=*|--ruler-pretrained|--ruler-pretrained=*|\
            --max-seq-length|--max-seq-length=*|--context|--context=*|--print-config)
                echo "majob.sh runs the fixed suites of the config's context; $arg is not allowed here." >&2
                echo "Use scripts/evaluate.sh for selected tasks or diagnostics." >&2
                exit 2 ;;
        esac
    done

fi

# Conda activation scripts may read unset variables; enable nounset afterwards.
if [[ -z "${PYRAMIDKV_PYTHON:-}" ]]; then
    source /home/ma-user/anaconda3/bin/activate "${PYRAMIDKV_CONDA_ENV:-torch218}"
    PYRAMIDKV_PYTHON=$(python -c 'import sys; print(sys.executable)')
fi
set -u
if (( niah_protocol )); then
    for arg in "$@"; do
        if [[ "$arg" == --print-config ]]; then
            exec "$PYRAMIDKV_PYTHON" -m pyramidkv.niah "$@"
        fi
    done
fi
# Runtime settings of SemanticLogKV's eval.sh/majob.sh (commit 4fd97c7) on this platform. A training job's
# default LD_LIBRARY_PATH can reach an older libcuda first; torch218's cu128 build needs these libraries first.
# Its NVTE_*/CUDNN_PATH settings serve Transformer Engine, which this project does not use.
export PATH=/usr/local/cuda-12.8/bin:${PATH}
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-32}
export CUDNN_LOGERR_DBG=${CUDNN_LOGERR_DBG:-1} CUDNN_LOGDEST_DBG=${CUDNN_LOGDEST_DBG:-stderr}
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0} NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-none}
export NCCL_NET_GDR_LEVEL=${NCCL_NET_GDR_LEVEL:-2} NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-4}
# Initialise CUDA once here (not just count devices through NVML), so a driver/library mismatch stops the job
# before torchrun starts, naming the libcuda that was loaded. Prints the devices this node can use.
CUDA_PROBE='
import ctypes, os, sys
import torch
try:
    torch.cuda.init()
except Exception as exc:
    try:
        version = ctypes.c_int()
        ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version))
        path = next((line.split()[-1] for line in open("/proc/self/maps") if "libcuda.so" in line), "?")
        found = f"loaded {path}, CUDA driver API {version.value}"
    except OSError as missing:
        found = f"libcuda.so.1 not loadable ({missing})"
    paths = os.environ.get("LD_LIBRARY_PATH", "")
    sys.exit(f"CUDA initialisation failed: {exc}\n{found}; torch needs CUDA {torch.version.cuda}\n"
             f"LD_LIBRARY_PATH={paths}")
print(torch.cuda.device_count())
'
VISIBLE_GPUS=$("$PYRAMIDKV_PYTHON" -c "$CUDA_PROBE")
[[ "$VISIBLE_GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "No CUDA device is visible to $PYRAMIDKV_PYTHON" >&2; exit 2; }
GPUS_PER_NODE=${MA_NUM_GPUS:-${NPROC_PER_NODE:-${LOCAL_WORLD_SIZE:-$VISIBLE_GPUS}}}
NUM_NODES=${MA_NUM_HOSTS:-${GROUP_WORLD_SIZE:-1}}
NODE_RANK=${VC_TASK_INDEX:-${NODE_RANK:-${GROUP_RANK:-0}}}
MASTER_ADDR=${MASTER_ADDR:-localhost}
if [[ -n "${MA_VJ_NAME:-}" ]]; then
    MASTER_ADDR="${MA_VJ_NAME}-${MA_TASK_NAME:?MA_TASK_NAME is required}-${MA_MASTER_INDEX:-0}.${MA_VJ_NAME}"
fi
MASTER_PORT=${MASTER_PORT:-6000}
for name in GPUS_PER_NODE NUM_NODES NODE_RANK MASTER_PORT; do
    [[ "${!name}" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "$name must be an integer: ${!name}" >&2; exit 2; }
done
EVAL_MASTER_PORT=${EVAL_MASTER_PORT:-$((MASTER_PORT + 1))}
NIAH_MASTER_PORT=${NIAH_MASTER_PORT:-$((MASTER_PORT + 2))}
for name in EVAL_MASTER_PORT NIAH_MASTER_PORT; do
    [[ "${!name}" =~ ^[1-9][0-9]*$ ]] && (( ${!name} <= 65535 )) || {
        echo "$name must be a port in 1..65535" >&2; exit 2;
    }
done
(( GPUS_PER_NODE > 0 && NUM_NODES > 0 && NODE_RANK < NUM_NODES )) || {
    echo "Invalid GPU count, node count or node rank" >&2; exit 2;
}
(( GPUS_PER_NODE <= VISIBLE_GPUS )) || {
    echo "$GPUS_PER_NODE GPU processes requested but only $VISIBLE_GPUS CUDA devices are visible;" \
         "set MA_NUM_GPUS or NPROC_PER_NODE to at most $VISIBLE_GPUS" >&2; exit 2;
}
if (( NUM_NODES > 1 )) && [[ "$MASTER_ADDR" == localhost || "$MASTER_ADDR" == 127.* || "$MASTER_ADDR" == ::1 ]]; then
    echo "Multi-node evaluation requires a shared, reachable MASTER_ADDR" >&2
    exit 2
fi
[[ "$EVAL_MASTER_PORT" != "$NIAH_MASTER_PORT" ]] || { echo "Evaluation stages need distinct ports" >&2; exit 2; }
export KV_BASELINE_EXPECTED_WORLD_SIZE=$((NUM_NODES * GPUS_PER_NODE))
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_IB_TIMEOUT=${NCCL_IB_TIMEOUT:-22}

if (( niah_protocol )); then
    export NPROC_PER_NODE=$GPUS_PER_NODE GROUP_WORLD_SIZE=$NUM_NODES NODE_RANK MASTER_ADDR EVAL_MASTER_PORT
    export LITGPT_EXPECTED_WORLD_SIZE=$KV_BASELINE_EXPECTED_WORLD_SIZE
    exec "$PYRAMIDKV_PYTHON" -m pyramidkv.niah "$@"
fi

# The YAML's top-level context: key (32k when absent) picks the stages.
CONTEXT=$(sed -n -E 's/^context:[[:space:]]*["'"'"']?([0-9a-z]+)["'"'"']?[[:space:]]*(#.*)?$/\1/p' "$CONFIG_FILE" | tail -n 1)
CONTEXT=${CONTEXT:-32k}
case "$CONTEXT" in
    32k) SUITES=(main niah) ;;
    64k|128k) SUITES=(long ruler) ;;
    *) echo "Unknown context '$CONTEXT' in $CONFIG_FILE (32k, 64k or 128k)" >&2; exit 2 ;;
esac

echo "Python=$PYRAMIDKV_PYTHON node=$NODE_RANK/$NUM_NODES GPUs/node=$GPUS_PER_NODE (visible $VISIBLE_GPUS) world_size=$KV_BASELINE_EXPECTED_WORLD_SIZE"
echo "Context $CONTEXT: suites ${SUITES[*]}"
for suite in "${SUITES[@]}"; do
    if (( NUM_NODES == 1 )); then
        # A fixed port may already be taken on the node; standalone rendezvous binds a free one.
        rendezvous=(--standalone)
        echo "Evaluating suite '$suite' on one node (free local port) using $CONFIG_FILE"
    else
        port=$EVAL_MASTER_PORT
        [[ "$suite" != "${SUITES[1]}" ]] || port=$NIAH_MASTER_PORT
        rendezvous=(--nnodes "$NUM_NODES" --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "$port")
        echo "Evaluating suite '$suite' at $MASTER_ADDR:$port using $CONFIG_FILE"
    fi
    # set -e stops here when a stage fails, so the second stage never runs after a failed first one.
    "$PYRAMIDKV_PYTHON" -m torch.distributed.run "${rendezvous[@]}" --nproc_per_node "$GPUS_PER_NODE" \
        -m pyramidkv.evaluate --config "$CONFIG_FILE" --suite "$suite" "$@"
done
