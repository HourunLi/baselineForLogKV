# Cascading KV Cache · Qwen3-8B-Base

本分支 `CascadingKV` 直接加载原始 Qwen3-8B-Base 的 LitGPT 权重和分词器，不训练。64 个 sink 和 8 级等宽队列，文档预填每 4,096 个位置更新一次，末块完成后冻结，提问与解码仅追加。计入非 sink 的 BF16 EMA。按紧凑位置重做 RoPE，采用完整归一化并排除 sink，可能与作者 Flash 近似分数路径有不同淘汰轨迹。 详见[算法、上游版本与验证](docs/cascade.md)。

## ModelArts

每个节点在本分支根目录执行一次，同一作业各节点命令一致。先确认已有 torch218、离线评测资产和 [YAML](./configs/cascadingkv_8b.yaml) 指向的 `lit_model.pth`、模型配置与 tokenizer。不会修改包或自动下载数据。目标环境为 Python 3.10、PyTorch 2.11.0+cu128、flash-attn 2.8.3、Triton 3.6.0、lm-eval 0.4.11、datasets 4.8.4。

```bash
# 一次启动，先跑主评测，再跑 32K 到 1M 的全部长评
bash majob.sh configs/cascadingkv_8b.yaml

# 只运行 64K 和 128K
bash majob.sh configs/cascadingkv_8b.yaml --lengths 64k,128k

# 只跑主评测
bash majob.sh configs/cascadingkv_8b.yaml --main

# 128K 每任务一条，验证真实权重、算子、显存和数据
bash majob.sh configs/cascadingkv_8b.yaml --lengths 128k --limit 1 --output outputs/probe/CascadingKV
```

默认共 14 个阶段。长评运行 32K、64K、128K、256K、512K 和 1M，每档分长任务与 RULER 两个阶段，每任务最多 100 个样本。包括 BABILong、PPL、Books、Turns、LongBench2、InfiniteBench 和 RULER。按上游协议，InfiniteBench 到 256K，RULER SQuAD 到 128K。主评测运行原生 49 个 main 入口和 20 个 NIAH/RULER 入口，默认不设样本上限。长评保留与主评测重叠的 32K 任务，结果分目录保存。显式指定 `--lengths` 或 `--suites` 时只跑所选长评。

YAML 的 `eval_main: true` 会把主评测排在 `eval_lengths` 的六档长评之前。任一阶段失败即停止，已完成的阶段保留各自的输出。只跑六档长评可将 `eval_main` 设为 `false`，或指定 `--lengths 32k,64k,128k,256k,512k,1m`。

命令末尾加 `--print-config` 可查看实际计划，无需 GPU。可用 `--lengths 128k,512k,1m` 限定档位，`--model DIR --tokenizer DIR --output DIR` 固定已有权重、分词器与输出。默认输出在 `outputs/CascadingKV/query_agnostic/base` 下，指定模型时在 `outputs/CascadingKV/query_agnostic/explicit` 下。可通过 `BASELINE_HF_CACHE` 选择离线缓存根，`LONG_PPL_DATA` 与 `LONG_PPL_BOOKS` 选择两个数据源。缺少注册任务资产时停止。

## 口径与预算

同权重对照用 [Ulysses A6](https://github.com/HourunLi/LogKV/blob/2f81f4bc685152168db5e45f1bcfef21058ff05d/exp/qwen8b-32k/eval_ablation_a6_without_cpt.yaml)，它用原始 Base 权重运行 P3。P3 默认加载 K12 CPT，须单列权重。默认目录缺少权重或指定分词器时停止。显式传入 `--model` 才允许从训练目录解析最新 step，正式对照建议直接传导出目录。每个作业内只对权重计算一次 SHA-256，跨阶段检查文件身份。

64K、128K 每档的完整长评各含 6 个长任务入口和 13 个 RULER 入口。只跑 RULER 和 LongBench v2 时，给长评命令加 `--suites ruler,longbench2`。常识推理和原版 LongBench 由 `--main` 覆盖。

使用 [Ulysses P3 完整评测](https://github.com/HourunLi/LogKV/blob/37df00c50e0e1e0a1cf651f889c20cdbd7e11210/exp/qwen8b-32k/eval_ulysses_p3_full.yaml) 的窗口和任务清单。主评测长度从 1,024 到 32,768，模型窗口为 33,792。每档在标称长度外留 1,024 个位置，32K 清除 YaRN，后续按长度缩放。旧 H2O 和 ChunkKV 主评测的 32,768 窗口需先核对再合并历史分数。

沿用 H2O 的文档隔离协议。每层每组从总容量中为问题和续写预留固定槽位，main 为 4,352，niah 为 1,024，Turns 单独预留 1,024 个交互位置。问题与输出超过预留量会报错。原窗口限制仍适用。文档独立预填并冻结后才输入问题，即便只在最后一块发生淘汰，首个预测也会读取压缩历史。短文档无需淘汰时按实际读取记录。旧协议结果请分开统计。

[边界识别](kvbench/boundary.py)保留原任务模板，按文档与问题切分 LongBench、LongBench v2、BoolQ、RULER、BABILong 和 InfiniteBench，Math.Find 的前置问题独立计算。PPL 和 Books 留出最后一个条件 token 追加，单 token 选项共享问题末行的分布。没有独立文档的常识等任务按最后一个条件 token 切分并标记为 `last_token`。

[预算](kvbench/budget.py) 以 P3 的 K24、P2048、逐档 B′ 为准，在保持 KV 维度的单层实例上核对注册缓存张量，排除共享 RoPE，再乘 36 层。每个 BF16 位置跨 36 层、8 个 KV 组占 147,456 字节。下表是满长输入加 1,024 个续写位置的分配推算。容量列以每层每组为单位，含续写或固定缓存容量。

| 长度 | P3 字节 | P3 目标压缩率 | 本方法容量 | 本方法 GiB |
| --- | ---: | ---: | ---: | ---: |
| 32K | 3,233,008,512 | 1.541× | 21840 | 3.0109 |
| 64K | 3,984,425,856 | 2.463× | 26912 | 3.7102 |
| 128K | 4,731,709,824 | 4.117× | 31960 | 4.4061 |
| 256K | 5,474,874,240 | 7.088× | 36984 | 5.0988 |
| 512K | 6,222,144,384 | 12.449× | 42032 | 5.7947 |
| 1M | 6,222,144,384 | 24.874× | 42032 | 5.7947 |

结果 JSON 中 `comparison_contract` 记录权重文件、分词器、代码哈希和依赖，`resolved_eval` 给出任务和配置。`cache_budget` 分开记录 P3 预算与全阶段各请求实际分配的最大值，使用完整窗口作为分母。`kv_compression.samples` 保存逐请求输入 token 哈希、逻辑槽位、实分配字节及相对于实际已前向位置的压缩率。合并的单 token 选项共享一次前向，每个选项分别记录上下文和该选项的输入哈希。`inference_metrics` 另报各阶段耗时和 CUDA 峰值。共享模型权重、RoPE、工作区和缓存分配不能合并解读为同一个指标。

结果中的 `kv_compression.coverage_by_task` 按任务汇总逻辑请求数 `requests` 和至少一次读取压缩历史的请求数 `compressed_history`。明细记录 `document_sha256`、`document_tokens`、`document_slots`、`appended_tokens`、`read_compressed_history` 和 `first_prediction_read_compressed_history`，可核对实际保留文档和首个预测是否已读取压缩历史。每个选项单独计数，似然评分排除最后一个不参与预测的输入位置。`full_prefill_only` 单独统计仅用完整预填末行的单 token 评分请求。三个字段不能按互补关系换算。

## 复核

```bash
python -m pytest -q tests
python -m tests.smoke_eval
```

单测覆盖计划、GQA、预填和后续追加、缓存重置、离线数据与双进程 Gloo 分发。后一个命令在 CPU 上运行五层随机模型和合成数据，经过 lm-eval 生成并检查结果。未在 ModelArts 的 A800 上实测完整 8B 或跑正式任务。见[同权重对照](docs/controls.md)和[评测器来源及许可证](kvbench/_vendor/niahlogkv/SOURCE.json)。项目自带运行所需源码，模型和离线数据由作业挂载。
