bash <<'SMOKE'
set -e
source /home/ma-user/anaconda3/bin/activate torch218
if [ -f mamba2/hybrid_attention.py ]; then cd mamba2; fi
test -f hybrid_attention.py || { echo "请在更新后的 Mamba2 分支根目录运行"; exit 1; }
export MAMBA2_TRITON=1 TRITON_INTERPRET=0 LOGKV_EVAL_PREFILL_CHUNK=2048
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_MAX_CONNECTIONS=32
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
unset PYTHONOPTIMIZE RANK LOCAL_RANK WORLD_SIZE
echo "Checking Hybrid SHA256..."
NVIDIA_VERIFIED_FILES=$(python fetch_nvidia.py --verify nvidia/mamba2-hybrid-8b-3t-128k)
export NVIDIA_VERIFIED_FILES
for K in 32 128 256 1024; do
python -u - "$K" <<'PY'
import os, sys, resource, threading, torch, triton_ssd
from collections import Counter
from time import perf_counter as now
from fetch_nvidia import CHECKPOINTS, HYBRID_REPO
from hybrid_attention import HybridAttention
from eval import MambaEval, _log_memory

N, D = int(sys.argv[1])*1024, 32
tag = "1M" if N == 1048576 else f"{N//1024}K"
path = os.getenv("NVIDIA_MAMBA_HYBRID_DIR") or str(CHECKPOINTS / HYBRID_REPO)
torch.cuda.set_device(0)
torch.set_grad_enabled(False)
print(tag, torch.cuda.get_device_name(), torch.__version__, path)
lm = MambaEval(path, "cuda:0", path, {"block_size":N+1024}, None, HYBRID_REPO)
assert lm.ssd_backend.startswith("triton-") and lm.cache_budget["attention_backend"] == "flash_sdpa"
def step(x, pos):
    return lm._forward(x, pos, x.numel()-1)[0,-1]
warm = step(torch.arange(4096, device="cuda"), 0)
step(warm.argmax().view(1), 4096)
del warm
lm.model.reset_cache()
torch.cuda.synchronize()
_log_memory("after warmup")

calls = Counter()
def count(fn, name):
    def run(*a, **kw):
        out = fn(*a, **kw)
        calls[name] += 1
        return out
    return run
triton_ssd.mix = count(triton_ssd.mix, "Triton")
HybridAttention._attend = staticmethod(count(HybridAttention._attend, "Flash"))
def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1])*os.sysconf("SC_PAGE_SIZE")/2**30
peak, done = rss(), threading.Event()
def monitor():
    global peak
    while not done.wait(.05):
        peak = max(peak, rss())
watch = threading.Thread(target=monitor, daemon=True)
watch.start()
torch.cuda.reset_peak_memory_stats()
text = "The quick brown fox jumps over the lazy dog. " * (N//10+2)
x = lm.tokenizer.encode(text)[:N].long().cuda()
assert x.numel() == N
torch.cuda.synchronize()
print(tag, "prefill", N, "tokens")
start = now()
y = step(x, 0)
token = y.argmax().view(1)
token.item()
torch.cuda.synchronize()
pre = now()-start
assert torch.isfinite(y).all() and calls == {"Triton":24*(N//2048), "Flash":4*(N//2048)}, calls
print(tag, "prefill PASS", dict(calls), f"{pre:.3f}s {N/pre:.1f} tok/s")
calls.clear()
start = now()
for j in range(D):
    y = step(token, N+j)
    token = y.argmax().view(1)
    token.item()
torch.cuda.synchronize()
dec = now()-start
done.set()
watch.join()
assert torch.isfinite(y).all() and calls == {"Triton":24*D, "Flash":4*D}, calls
b = lm.model.cache_budget()
assert lm.model.position == N+D and b["kv_used_bytes"] == 16384*(N+D)
print(tag, "decode PASS", dict(calls))
print(f"[PASS] {tag} prefill={pre:.3f}s {N/pre:.1f}tok/s decode={D/dec:.2f}tok/s {dec*1000/D:.2f}ms/tok "
      f"GPU_alloc={torch.cuda.max_memory_allocated()/2**30:.2f} GPU_reserved={torch.cuda.max_memory_reserved()/2**30:.2f} "
      f"cache={b['persistent_cache_bytes']/2**30:.2f} CPU_sampled={max(peak,rss()):.2f} "
      f"CPU_with_load={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.2f} GiB")
PY
done
SMOKE
