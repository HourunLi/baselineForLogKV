# 128K 同权重对照

按两组各三项核查已有结果，只补空缺。每组分别跑 Full Attention、LogKV P3 和 ChunkKV（流式版）。一组使用原始 Qwen3-8B-Base，另一组固定论文 K12 CPT 的同一个导出目录。两组都复用 Base tokenizer，免训练。比较时核对实际 checkpoint 文件、tokenizer、样本编号、提示哈希、截断、问题可见时点与解码协议。历史结果缺少这些证据时注明无法确认。

## 通用设置

每个 ModelArts 作业每节点执行一次以下设置，再按作业选下面一条命令。使用已有 torch218 环境。K12 路径来自 P3 配置，如果论文使用某一个 step，把 K12 固定到该 step 的目录，避免自动选择较新的权重。LitGPT 的 eval.sh 需能在 checkpoint 目录写作业同步标记。

```bash
ROOT_DATA=/home/ma-user/work/bucket-pangu-green/lihourun
BASE="$ROOT_DATA/checkpoints/Qwen/Qwen3-8B-Base"
K12="$ROOT_DATA/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k"
export HF_HOME="$ROOT_DATA/data/hf_cache"
export LONG_PPL_DATA="$HF_HOME/long_ppl_data/emozilla--pg19-test"
export LONG_PPL_BOOKS="$HF_HOME/long_ppl_books_1m/emozilla--pg19"
export EVAL_MAIN=0 EVAL_LENGTHS=128k YARN_MODE=per_length EVAL_TOKENIZER_DIR="$BASE"
export EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2,infinitebench
export MAIN_ONLY=0 NIAH_ONLY=0 LONG_EVAL_LIMIT=100
unset LIMIT
```

## Full Attention 和 LogKV P3

分别在 LogKV 的 Ulysses 分支根目录运行，核对版本 `2f81f4bc685152168db5e45f1bcfef21058ff05d`。Full CPT 的 YAML 默认继承旧 Gamma 路径，保留下面的显式权重覆盖。

```bash
EVAL_CHECKPOINT_DIR="$BASE" bash eval.sh exp/qwen8b-32k/eval_full_dense.yaml
EVAL_CHECKPOINT_DIR="$K12"  bash eval.sh exp/qwen8b-32k/eval_full_cpt_dense.yaml
bash eval.sh exp/qwen8b-32k/eval_ablation_a6_without_cpt.yaml
EVAL_CHECKPOINT_DIR="$K12"  bash eval.sh exp/qwen8b-32k/eval_ulysses_p3_full.yaml
```

## ChunkKV

在 baselineForLogKV 的 `chunkKV` 分支根目录运行，核对版本 `5392d47e965e0650aefc2157cd6eea250d8bf0b8`。两条命令分别需要把 `P3_JSON` 设为对应权重的真实 128K P3 结果 JSON 完整路径。Base 对照 A6 固定原始 Base 权重和分词器，忽略路径覆盖。其结果为 `$ROOT_DATA/ckpt-logKV/qwen8b-base/evaluate/ulysses_base_a6_without_cpt/long128k/eval_results_*.json`。K12 的 P3 默认写入相应权重目录的 `evaluate/ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3_full/long128k/eval_results_*.json`。核实 `checkpoint_dir`、`log_kv_alpha_swap_policy=p3`、`log_kv_cluster_k_max=24` 与 `log_kv_alpha_exact_tokens=2048`。不传 JSON 会沿用旧 K48 预算。

```bash
bash majob.sh configs/chunkkv/jobs/chunkkv_8b.yaml --no-main --lengths 128k --model "$BASE" --tokenizer "$BASE" --logkv-budget-result "${P3_JSON:?set Base P3 result file}" --output outputs/control128k/base
bash majob.sh configs/chunkkv/jobs/chunkkv_8b.yaml --no-main --lengths 128k --model "$K12"  --tokenizer "$BASE" --logkv-budget-result "${P3_JSON:?set K12 P3 result file}" --output outputs/control128k/k12
```

在任一 ChunkKV 命令末尾加 `--print-config` 可只检查配置。核对值为 132,096 位置窗口、YaRN 4、6 项长任务和 13 项 RULER，每任务 100 条。若 P3 报告的 `cache_budget.persistent_cache_bytes` 为 4,731,709,824 字节（每层 131,436,384），ChunkKV 每层每位置 4,096 字节 BF16 KV 和 8 字节绝对位置，可分配 32,026 个位置，共 4,731,649,344 字节。若实际值不同，核查权重、配置和版本后以 JSON 为准。每 2,048 token 重选一次，峰值仍含当前块及工作区。放开容量的 Full Attention 只作同权重质量参照。

以上为命令核查和预算推算。已经用合成预算文件检查 ChunkKV 的参数解析及任务计划，尚未读取 ModelArts 的评测结果。
