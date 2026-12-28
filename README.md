# CentroidKV · Qwen3-8B-Base

本分支 `CentroidKV` 直接加载原始 Qwen3-8B-Base 的 LitGPT 权重和分词器，不训练。按 P3 字节上限留出续写空间。较长输入在原实现 10 轮后仍超限时继续按最终比例合并。256K 起的满长实验请标注 extended rounds。 详见[算法、上游版本与验证](docs/centroid.md)。

## ModelArts

每个节点在本分支根目录执行一次，同一作业各节点命令一致。先确认已有 torch218、离线评测资产和 [YAML](./configs/centroidkv_8b.yaml) 指向的 `lit_model.pth`、模型配置与 tokenizer。不会修改包或自动下载数据。目标环境为 Python 3.10、PyTorch 2.11.0+cu128、flash-attn 2.8.3、Triton 3.6.0、lm-eval 0.4.11、datasets 4.8.4。

```bash
# 一次启动，先跑主评测，再跑 32K 到 1M 的全部长评
bash majob.sh configs/centroidkv_8b.yaml

# 只运行 64K 和 128K
bash majob.sh configs/centroidkv_8b.yaml --lengths 64k,128k

# 只跑主评测
bash majob.sh configs/centroidkv_8b.yaml --main

# 128K 每任务一条，验证真实权重、算子、显存和数据
bash majob.sh configs/centroidkv_8b.yaml --lengths 128k --limit 1 --output outputs/probe/CentroidKV
```

默认共 14 个阶段。长评运行 32K、64K、128K、256K、512K 和 1M，每档分长任务与 RULER 两个阶段，每任务最多 100 个样本。包括 BABILong、PPL、Books、Turns、LongBench2、InfiniteBench 和 RULER。按上游协议，InfiniteBench 到 256K，RULER SQuAD 到 128K。主评测运行原生 49 个 main 入口和 20 个 NIAH/RULER 入口，默认不设样本上限。长评保留与主评测重叠的 32K 任务，结果分目录保存。显式指定 `--lengths` 或 `--suites` 时只跑所选长评。

YAML 的 `eval_main: true` 会把主评测排在 `eval_lengths` 的六档长评之前。任一阶段失败即停止，已完成的阶段保留各自的输出。只跑六档长评可将 `eval_main` 设为 `false`，或指定 `--lengths 32k,64k,128k,256k,512k,1m`。

命令末尾加 `--print-config` 可查看实际计划，无需 GPU。可用 `--lengths 128k,512k,1m` 限定档位，`--model DIR --tokenizer DIR --output DIR` 固定已有权重、分词器与输出。默认输出在 `outputs/CentroidKV/query_agnostic/base` 下，指定模型时在 `outputs/CentroidKV/query_agnostic/explicit` 下。可通过 `BASELINE_HF_CACHE` 选择离线缓存根，`LONG_PPL_DATA` 与 `LONG_PPL_BOOKS` 选择两个数据源。缺少注册任务资产时停止。

## 口径与预算

同权重对照用 [Ulysses A6](https://github.com/HourunLi/LogKV/blob/2f81f4bc685152168db5e45f1bcfef21058ff05d/exp/qwen8b-32k/eval_ablation_a6_without_cpt.yaml)，它用原始 Base 权重运行 P3。P3 默认加载 K12 CPT，须单列权重。默认目录缺少权重或指定分词器时停止。显式传入 `--model` 才允许从训练目录解析最新 step，正式对照建议直接传导出目录。每个作业内只对权重计算一次 SHA-256，跨阶段检查文件身份。

64K、128K 每档的完整长评各含 6 个长任务入口和 13 个 RULER 入口。只跑 RULER 和 LongBench v2 时，给长评命令加 `--suites ruler,longbench2`。常识推理和原版 LongBench 由 `--main` 覆盖。

使用 [Ulysses P3 完整评测](https://github.com/HourunLi/LogKV/blob/37df00c50e0e1e0a1cf651f889c20cdbd7e11210/exp/qwen8b-32k/eval_ulysses_p3_full.yaml) 的窗口和任务清单。主评测长度从 1,024 到 32,768，模型窗口为 33,792。每档在标称长度外留 1,024 个位置，32K 清除 YaRN，后续按长度缩放。旧 H2O 和 ChunkKV 主评测的 32,768 窗口需先核对再合并历史分数。

长评使用 `query_agnostic` 协议。沿用任务模板和分词结果，按[文档边界](kvbench/boundary.py)先处理文档，完成缓存压缩后再追加问题、选项和回答提示。LongBench v2 的四个单 token 选项共享问题末行的 logits。InfiniteBench Math.Find 的前置问题单独编码，不参与文档压缩。Turns 先缓存文档，再连续回答四轮，预留 1,024 个交互位置。PPL 和 Books 在文档缓存完成后追加最后一个条件 token，保持原评分区间。原生主评测中没有独立文档边界的任务标记为 `last_token`，只保留最后一个提示 token 用于追加，不能据此认定问题已隔离。

除 Turns 外，按 H₂O 的阶段规则预留交互空间。RULER 和原生 NIAH 阶段固定预留 1,024 个位置，main 阶段预留 4,352 个位置以容纳 PPL 尾部。Turns 沿用原有的独立预留量，文档容量只扣除 1,024 个位置。文档容量等于总容量减去预留量，同一份文档的保留量不随问题长度改变。问题和目标合计超过预留量时会报错。文档能放入剩余容量时保留全部 KV，跳过合并。

[预算](kvbench/budget.py) 以 P3 的 K24、P2048、逐档 B′ 为准，在保持 KV 维度的单层实例上核对注册缓存张量，排除共享 RoPE，再乘 36 层。每个 BF16 位置跨 36 层、8 个 KV 组占 147,456 字节。下表是满长输入加 1,024 个续写位置的分配推算。容量列以每层每组为单位，含续写或固定缓存容量。

| 长度 | P3 字节 | P3 目标压缩率 | 本方法容量 | 本方法 GiB |
| --- | ---: | ---: | ---: | ---: |
| 32K | 3,233,008,512 | 1.541× | 21925 | 3.0109 |
| 64K | 3,984,425,856 | 2.463× | 27021 | 3.7108 |
| 128K | 4,731,709,824 | 4.117× | 32088 | 4.4066 |
| 256K | 5,474,874,240 | 7.088× | 37128 | 5.0988 |
| 512K | 6,222,144,384 | 12.449× | 42196 | 5.7947 |
| 1M | 6,222,144,384 | 24.874× | 42196 | 5.7947 |

结果 JSON 中 `comparison_contract` 记录权重文件、分词器、代码哈希和依赖，`resolved_eval` 给出任务和配置。`cache_budget` 分开记录 P3 预算与全阶段各请求实际分配的最大值，使用完整窗口作为分母。`kv_compression.samples` 保存逐请求输入 token 哈希、逻辑槽位、实分配字节及相对于实际已前向位置的压缩率。合并的单 token 选项共享一次前向，每个选项分别记录上下文和该选项的输入哈希。`inference_metrics` 另报各阶段耗时和 CUDA 峰值。共享模型权重、RoPE、工作区和缓存分配不能合并解读为同一个指标。

复核首个预测时，查看 `kv_compression.samples` 中的 `query_visibility`、`document_sha256` 和 `first_prediction_read_compressed_history`。同一文档更换问题时，在截断后的文档 token 一致的条件下，文档哈希应一致。已压缩的长文档应在首个预测前读取压缩历史。未触发压缩的短文档该标记为假。`coverage_by_task.compressed_history` 只统计至少一次读取压缩历史的请求，不能单独证明首个预测已读取。选择题按选项计数，Turns 按文档计数。新结果与旧版整段预填结果应分开统计。

## 复核

```bash
python -m pytest -q tests
python -m tests.smoke_eval
```

单测覆盖计划、GQA、预填和后续追加、缓存重置、离线数据与双进程 Gloo 分发。后一个命令在 CPU 上运行五层随机模型和合成数据，经过 lm-eval 生成并检查结果。未在 ModelArts 的 A800 上实测完整 8B 或跑正式任务。见[同权重对照](docs/controls.md)和[评测器来源及许可证](kvbench/_vendor/niahlogkv/SOURCE.json)。项目自带运行所需源码，模型和离线数据由作业挂载。
