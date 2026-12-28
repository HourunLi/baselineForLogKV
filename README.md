# ChunkKV baseline（`chunkKV` 分支）

## Qwen3-8B-Base 与 Ulysses 等字节评测

ChunkKV 直接加载原始 Qwen3-8B-Base，免训练。常驻缓存字节上限来自 [Ulysses K48 Hybrid，P1024，B′=182](https://github.com/HourunLi/LogKV/blob/4f39a5c16d5e81e4df080180648c3269fc59f2b2/exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k48_p1024_hybrid.yaml)。该参照使用 K12 CPT 权重，比较分数时需考虑权重差异。

在 ModelArts 的项目根目录，每个节点执行对应命令一次。

```bash
# 32K–1M 六档长评，每档依次运行 main 和 RULER，每任务最多 100 条
bash majob.sh configs/chunkkv/jobs/chunkkv_8b.yaml

# 原生 32K 主评测，49 个 main 入口和 20 个 NIAH 入口，默认不限样本
bash majob.sh configs/chunkkv/jobs/chunkkv_8b.yaml --main --lengths none
```

六档包括 RULER、BABILong、LongBench v2、多轮 NIAH、总 PPL 和 Books PPL 全部曲线点。InfiniteBench 覆盖到 256K，RULER SQuAD 覆盖到 128K。总 PPL 默认读取 `$HF_HOME/long_ppl_data/emozilla--pg19-test`，Books 各档共用 `$HF_HOME/long_ppl_books_1m/emozilla--pg19`。缺少必需数据时报错。

| 长度 | Ulysses 上限（B） | 每层容量 | ChunkKV 常驻字节（B） | 字节压缩比 |
|---|---:|---:|---:|---:|
| 32K | 3,244,618,368 | 21,961 | 3,244,605,984 | 1.54× |
| 64K | 3,991,888,512 | 27,018 | 3,991,747,392 | 2.46× |
| 128K | 4,739,158,656 | 32,076 | 4,739,036,544 | 4.11× |
| 256K | 5,486,428,800 | 37,134 | 5,486,325,696 | 7.07× |
| 512K | 6,233,698,944 | 42,192 | 6,233,614,848 | 12.43× |
| 1M | 6,233,698,944 | 42,192 | 6,233,614,848 | 24.83× |

每层每个位置含 8 组 BF16 K/V 和一个共享 int64 绝对位置。每层容量为 `floor(上限字节 / (36 × (4096 + 8)))`。预填充每块 2,048 token，观察窗 64，按绝对位置每 10 个 token 分块，各层独立选块。整块保留会留少量空槽，解码沿用同一固定空间。

压缩比为同窗口 BF16 Full KV 字节除以实际分配的常驻字节。长评窗口含额外 1,024 个生成位置。原生 main 使用相同的 32K 字节上限，窗口为 32,768，压缩比为 1.49×。整卡峰值另计。

正式评测在固定总容量内先压缩并冻结文档，再追加问题和答案。main 每层预留 4,352 个位置，RULER 和多轮 NIAH 各预留 1,024 个位置。长文 PPL 将最后一个条件 token 留到冻结后计算。逐请求字段 `first_prediction_read_compressed_history` 标明首个预测是否读到压缩历史，文档短于容量时可为 `false`。详见[协议说明](docs/NIAH_CHUNKKV.md)。

结果写入 `outputs/niahlogkv/8b/baseline/chunkkv/query_agnostic/ulysses-k48-p1024-hybrid/`。长评分别写到 `long<长度>/{main,niah}/`，主评测写到根下的 `main/` 和 `niah/`。追加 `--print-config` 可查看每阶段的 `kv_capacity_per_layer`。结果 JSON 的 `cache_budget` 记录 `reference_logkv_bytes`、`persistent_cache_bytes`、`unused_reference_bytes` 和 `kv_byte_compression_factor`。显式使用 `--logkv-budget-k 12`、`24` 或 `48` 仍可选择历史 v2 预算。单窗口也可用 `--logkv-budget-result` 指定 LogKV 结果 JSON。

## niahLogKV 同缓存预算评测

评测器基于 `HourunLi/LogKV` 的 `niahLogKV@a126a1b`。ChunkKV 默认加载原始 Qwen3-1.7B-Base。LogKV 和它的 dense 同权重对照加载该规模的 gamma CPT checkpoint。`--model-size 8b` 同样按后端选择 8B Base 或 8B CPT。正式对照使用流式 ChunkKV，逐层常驻 K/V 和位置索引一并计入预算。六档长度、YaRN、任务、生成与评分接口随仓库提供。

```bash
# 先查看完整计划，包括权重、每阶段任务和样本上限
python -m chunkkv.niah --print-config
# 单机，全量 32K 主线 + 32K–1M 六档
bash scripts/chunkkv_evaluate_all.sh
# 先在 1M 的 RULER 运行每任务 2 条
bash scripts/chunkkv_evaluate_all.sh --lengths 1m --suites ruler --limit 2
# 同一个参数组合可用 --backend logkv 或 --backend dense
# 平台多机每节点执行一次
bash majob.sh configs/chunkkv/jobs/chunkkv_1.7b.yaml
# 8B 六档长评
bash majob.sh configs/chunkkv/jobs/chunkkv_8b.yaml
```

权重选择、各档实际字节、数据要求及验证范围见 [niahLogKV 对照说明](docs/NIAH_CHUNKKV.md)。

## 原 SemanticLogKV 实验


本分支是 [ChunkKV](https://arxiv.org/html/2502.00299v5) 的独立项目，作为 SemanticLogKV 的对比 baseline（DMS 在 `DMS` 分支单独维护，本项目不含其代码）。统一规则见 [AGENTS.md](AGENTS.md)、[Baseline 实现规范](docs/BASELINE_IMPLEMENTATION_GUIDE.md) 与 [环境与避坑清单](docs/BASELINE_ENVIRONMENT.md)。ChunkKV 免训练：prompt 先完整 prefill，再按观察窗注意力选出整块（默认 10 token）原始 K/V 加观察窗保留，生成 token 直接追加；支持论文的层间索引复用。**ChunkKV 的配置、模型和训练/评测运行代码均在本项目内，不需要相邻 `litgpt` 或 SemanticLogKV checkout。**

- **配置与模型**：自有平铺实验配置在 `configs/chunkkv/experiment_qwen1.7b_32k.yaml`，直接加载其中原始 Base 的 `lit_model.pth`（兼容 LitGPT 权重格式，不转换），即 CPT 的同一起点。
- **评测**：本地运行快照在 `chunkkv/_vendor/semanticlogkv/`，`ChunkKVLM` 继承其中 `LogKVLM` 的请求、生成、打分与 KV/速度指标；同一入口还可跑 `--backend logkv`（SemanticLogKV）与 `--backend dense`（Full KV），结果带 `comparison_contract`。`scripts/chunkkv_evaluate_all.sh --legacy` 按 Semantic 当前默认脚本分两阶段跑：47 个主任务入口（含 33 个 LongBench/LongBench-E）及三种 NIAH；正式评测为 32K；任务配置独立保存在本项目内。另有 64K / 128K 长文本评测（`--context 64k|128k`），ChunkKV 在其中流式运行、与 SemanticLogKV 同内存，见 [docs/CHUNKKV.md](docs/CHUNKKV.md#64k--128k-长文本流式同内存)。
- **预算**：默认按参考 LogKV 缓存的持久分配字节对齐（同其 SWA 对照口径）；也可用 `--budget-from-result` 按 SemanticLogKV 实测保留条目数对齐，或 `--budget` / `--keep-ratio`。
- **训练接口（可选对照）**：ChunkKV 本身不训练；`scripts/chunkkv_train.sh` 用本地训练运行快照和同一份自有实验配置做同数据、同预算的 dense CPT，供 "CPT + ChunkKV" 对照。

服务器项目根为 `/data/lihourun/baselineForLogKV/chunkKV`。SemanticLogKV 项目位于 `/data/lihourun/semanticLogKV`，仅作为独立对照项目；比较其训练权重时用 `--model` 指定实际 checkpoint。原始权重、训练数据和缓存的默认位置仍保留现有 `/home/ma-user/...`，可分别通过 `CHUNKKV_BASE_CHECKPOINT`、`CHUNKKV_DATA_DIR`、`CHUNKKV_HF_CACHE` 覆盖。
ChunkKV 使用 Python 3.10–3.13、PyTorch >= 2.7。

```bash
cd /data/lihourun/baselineForLogKV/chunkKV
# 在 SemanticLogKV 的评测环境 torch218 中直接运行，无需安装本项目，不改动其中任何包
python -m chunkkv.evaluate --suite main --print-config
python -m chunkkv.evaluate --suite niah --print-config
python -m chunkkv.train --print-config
bash scripts/chunkkv_evaluate_all.sh --legacy --limit 4 --output outputs/cmp-chunkkv
bash scripts/chunkkv_evaluate_all.sh --legacy --backend logkv --model /path/to/semanticlogkv/ckpt --limit 4 --output outputs/cmp-logkv
# 比较各阶段本次生成的结果文件；将 TIMESTAMP 替换为实际文件名中的时间戳
python -m chunkkv.compare_results outputs/cmp-chunkkv/main/eval_results_TIMESTAMP.json outputs/cmp-logkv/main/eval_results_TIMESTAMP.json
python -m pytest -q tests/chunkkv
```

训练平台作业使用根目录 `majob.sh`，沿用 Semantic 的 `MA_*` 节点约定，默认激活 `torch218`，
直接执行 Base + ChunkKV 的完整 32K 评测：

```bash
bash majob.sh configs/chunkkv/experiment_qwen1.7b_32k.yaml --output outputs/chunkkv-base-32k-full
```

每个节点执行一次，先 main（47 个入口）再 NIAH（3 个入口，仅 32768），main 失败即停止；`chunkkv.evaluate` 必须显式给出
`--suite` 或 `--tasks`。评测环境为 SemanticLogKV 的 torch218，代码适配它（当前 lm-eval 0.4.11、datasets 4.8.4；启动时只检查 `lm-eval>=0.4.9`、`datasets>=4.7`），
不要向其中安装本项目的 extra；可用 `python -m chunkkv.check_dataset_cache` 检查共享离线缓存是否都能被该版本读取。环境选择、多节点参数、实现细节、
预算口径与验证记录见 [docs/CHUNKKV.md](docs/CHUNKKV.md)。尚未在 CUDA 上用真实权重运行。

