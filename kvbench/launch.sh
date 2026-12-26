#!/usr/bin/env bash
# Called by majob.sh once per node for the query-agnostic 32K–1M evaluation.
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ $# == 0 ]]; then
    echo 'Usage: bash majob.sh configs/<method>_8b.yaml [--lengths 128k] [--suites ruler] [--print-config]' >&2
    exit 2
fi
# Disabling writes alone still lets every rank read corrupt .pyc files from the shared checkout.
export PYTHONPYCACHEPREFIX=/dev/null PYTHONDONTWRITEBYTECODE=1
# Conda activation scripts may read unset variables; enable nounset afterwards.
if [[ -z "${BASELINE_PYTHON:-}" ]]; then
    source /home/ma-user/anaconda3/bin/activate "${BASELINE_CONDA_ENV:-torch218}"
    BASELINE_PYTHON=$(python -c 'import sys; print(sys.executable)')
fi
set -u
for arg in "$@"; do
    if [[ "$arg" == --print-config || "$arg" == --help ]]; then exec "$BASELINE_PYTHON" -m kvbench.run "$@"; fi
done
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
VISIBLE_GPUS=$("$BASELINE_PYTHON" -c "$CUDA_PROBE")
[[ "$VISIBLE_GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "No CUDA device is visible to $BASELINE_PYTHON" >&2; exit 2; }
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
# kvbench.run validates and assigns consecutive rendezvous ports from this base.
[[ "$EVAL_MASTER_PORT" =~ ^[1-9][0-9]*$ ]] && (( EVAL_MASTER_PORT <= 65535 )) || {
    echo "EVAL_MASTER_PORT must be a port in 1..65535" >&2; exit 2;
}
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
export KV_BASELINE_EXPECTED_WORLD_SIZE=$((NUM_NODES * GPUS_PER_NODE))
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_IB_TIMEOUT=${NCCL_IB_TIMEOUT:-22}

export NPROC_PER_NODE="$GPUS_PER_NODE" MASTER_ADDR NODE_RANK EVAL_MASTER_PORT
export LITGPT_EXPECTED_WORLD_SIZE="$KV_BASELINE_EXPECTED_WORLD_SIZE"
exec "$BASELINE_PYTHON" -m kvbench.run "$@"
