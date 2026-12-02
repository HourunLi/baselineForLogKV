# ChunkKV baseline（`chunkKV` 分支）

## 与 Qwen3-8B LogKV v2 对齐常驻缓存字节

按同一评测窗口的实体 int8 LogKV v2 已注册缓存字节给 baseline 定预算。默认 K=12、B′=695。
可用 `--logkv-budget-k 24` 或 `--logkv-budget-k 48` 将全套任务切换到另外两组预算。

```bash
bash majob.sh configs/chunkkv/jobs/chunkkv_8b.yaml
```

命令先运行原生 32K 主线，再分档运行 32k、64k、128k、256k、512k、1M。各档包括 RULER、BABILong、LongBench v2、多轮 NIAH、总 PPL 和 Books PPL。InfiniteBench 覆盖至 256K，RULER SQuAD 覆盖至 128K。主线已完成的 32K 任务按名称去重。8B 任务缺数据时会报错。

总 PPL 使用 `HF_HOME/long_ppl_data/emozilla--pg19-test`。512K 和 1M 的 Books PPL 使用 `HF_HOME/long_ppl_books_1m/emozilla--pg19`。这两档的两个 PPL 语料都需要至少 1,048,576 token 的完整文档。

如需对齐某一次运行，在单一窗口的命令中用 `--logkv-budget-result` 加该次 LogKV 结果 JSON 的路径。
匹配读取 `cache_budget.persistent_cache_bytes` 并校验 Full KV 窗口和参考字节。Streaming ChunkKV 每条保留位置另计每层一份 int64 位置。容量向下取整到跨 36 层的完整位置。

在结果的 `cache_budget` 核对 baseline 的 `persistent_cache_bytes`、参考的
`reference_logkv_bytes` 和整数容量取整余量 `unused_reference_bytes`。
对照质量时固定同一权重、tokenizer、窗口和样本。整卡 CUDA 峰值另行记录。


## niahLogKV 同缓存预算评测

当前完整评测采用 `HourunLi/LogKV` 的 `niahLogKV@a126a1b`。ChunkKV 默认加载原始 Qwen3-1.7B-Base。LogKV 和它的 dense 同权重对照加载该规模的 gamma CPT checkpoint。`--model-size 8b` 同样按后端选择 8B Base 或 8B CPT。正式对照使用流式 ChunkKV，逐层常驻 K/V 和位置索引一并计入预算。六档长度、YaRN、任务、生成与评分接口随仓库提供。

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
# 8B 完整评测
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

