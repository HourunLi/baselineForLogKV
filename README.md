# Infini-Attention × Qwen3-8B-Base

本分支在原始 Qwen3-8B-Base 上训练 GQA Infini-Attention。新版修正压缩记忆的位置编码，使用独立的训练目录，提供三档和四档长测入口，也可单独补评 64K 和 512K。旧命令和旧 CPT 保持原有计算。

## 新版训练和长测

已有原始 Hugging Face 模型、ProLong 和评测数据时，在 ModelArts 的 torch218 环境分两个作业执行，每节点一次。第一个作业预检、准备数据、训练并导出。等它成功后再提交第二个纯评测作业。

```bash
bash majob.sh configs/infini_cpt_v2.yaml
```

已有完整的 V2 CPT 时，可直接运行四档长测。

```bash
bash majob.sh configs/infini_4.yaml
```

四档分别跑 19、19、18、17 个任务入口，共 73 个，结果写入 `evaluate/ulysses-p3-k24-p2048-pre-rope-4/`。如只需原来的 32K、256K、1M 三档，仍可运行 `bash majob.sh configs/infini_3.yaml`，共 54 个入口，输出目录不变。

只补评 64K 和 512K 时，复用同一份 V2 CPT，每节点运行一次以下命令。两档分别跑 19 和 17 个任务入口，结果单独写入 `evaluate/ulysses-p3-k24-p2048-pre-rope-64k-512k/`。

```bash
bash majob.sh configs/infini_64k_512k.yaml
```

每个节点启动时在本地 `/tmp/infini-pyc.*` 创建独立的 Python 字节码缓存。该次启动的各阶段和本机各 rank 共用它，退出时清理。遇到共享目录中损坏的 `.pyc` 时无需手动删除。

仅缺底模时可在联网准备机下载 [Qwen 官方 HF 原始权重](https://huggingface.co/Qwen/Qwen3-8B-Base/tree/49e3418fbbbca6ecbdf9608b4d22e5a407081db4)，把完整目录上传到 `/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-8B-Base` 或指定 `INFINI_QWEN_BASE`。保留 safetensors 分片、索引和原始 tokenizer。训练与评测作业均离线。

```bash
hf download Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 --local-dir Qwen3-8B-Base
```

新版按[原论文位置编码说明](https://arxiv.org/pdf/2404.07143#page=7)在 Q/K 归一化后、RoPE 之前读写 Linear 记忆。局部因果 SDPA 使用 RoPE。跨预填块时仅保存未旋转的 K，在局部计算时临时旋转，避免额外一份持久缓存。每 2,048 token 才向记忆提交一段。各组共享 M、z，门控按查询头学习。

训练使用原有 32K ProLong 数据，不加合成检索问答或 passkey 微调。全局 batch 64，每卡 batch 1，总卡数须整除 64。4,000 步共 8,388,608,000 个输入 token。FP32 主权重和 AdamW 状态配合 BF16 混合计算。门控使用 FP32 参数和独立的 1e-3 峰值学习率，不施加权重衰减。主干峰值 5e-6。两组都预热 200 步再按相同比例余弦衰减。逐步打印损失，首步和每 100 步记录门控分布。此配方需在验证集核验，不代表已经复现论文指标或与 LogKV P3 使用同一训练数据。

作业默认输出到 `/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/Infini-Attention/pre-rope/${MA_VJ_NAME}`，每 800 步及结束时保存分片、优化器和数据进度。完整训练计划包含五份分片断点和一份模型导出，按 FP32 参数与两份 Adam 动量粗估需 525 GB，另留存储余量和数据准备空间。可先加 `--print-config` 预览，或用 `--steps 1` 做一个实际更新。恢复时在相同卡数的新作业中用 `--resume` 指向原作业已写完 `progress.json` 的 `step-N` 目录。例如使用固定试跑目录后换到正式作业输出。

```bash
INFINI_OUTPUT_ROOT=/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/Infini-Attention/pre-rope/probe bash majob.sh configs/infini_cpt_v2.yaml --steps 1
```

```bash
bash majob.sh configs/infini_cpt_v2.yaml --resume /home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/Infini-Attention/pre-rope/probe/smoke/steps-1/step-1
```

评测只自动选择 `pre-rope/*/cpt` 中唯一完整的新版正式导出。多个候选时用 `INFINI_CHECKPOINT_DIR` 指定完整的 `cpt` 目录。旧 CPT、试跑、半程分片或文件哈希不匹配均不能用作新正式导出。

三套长测均覆盖 RULER、BABILong、普通 PPL、书籍 PPL、Turns、LongBench2 和 InfiniteBench，每任务上限 100，不执行独立 main 评测。`ruler_qa_squad` 最高跑到 128K，InfiniteBench 最高跑到 256K。普通 PPL 和书籍 PPL 路径同下方 Ulysses 长测。可加 `--print-config` 或 `--preflight` 检查。

推理保留训练时的 2,048-token 分段。按 [Ulysses P3](https://github.com/HourunLi/LogKV/tree/37df00c50e0e1e0a1cf651f889c20cdbd7e11210) 的单序列常驻字节作上限。每档报告实际分配和峰值，单独给出满窗口 BF16 KV 压缩倍数。原生缓存低于上限。

| 长度 | P3 上限（B） | Infini 常驻（B） | 满窗口压缩率 |
|---|---:|---:|---:|
| 32K + 1,024 | 3,233,008,512 | 321,011,712 | 15.52× |
| 64K + 1,024 | 3,984,425,856 | 321,011,712 | 30.57× |
| 128K + 1,024 | 4,731,709,824 | 321,011,712 | 60.68× |
| 256K + 1,024 | 5,474,874,240 | 321,011,712 | 120.89× |
| 512K + 1,024 | 6,222,144,384 | 321,011,712 | 241.30× |
| 1M + 1,024 | 6,222,144,384 | 321,011,712 | 482.13× |

### A800 上的融合注意力

新版训练和长测命令默认使用 `INFINI_TRITON=auto`。在 SM80 上，每个 rank 先以独立的短序列对照原 PyTorch 路径，核对局部注意力与记忆读出、六项梯度、预填、解码和段末记忆更新。仅当全组检查通过且 Triton 版本一致时，启动日志会出现 `[Infini] triton-… SM80 self-check passed`。若缺少 Triton、设备不匹配或自检失败，所有进程统一使用原路径并打印原因。`INFINI_TRITON=1` 要求自检通过，`INFINI_TRITON=0` 可强制使用原路径。正式计算中出现错误会直接停止，避免重复写入缓存。导出的 `training.json` 和评测的 `cache_budget` 记录 `attention_backend`。

融合路径面向单序列的 Qwen3-8B pre-RoPE 配置。它合并局部 RoPE 与未旋转的 ELU 特征计算，融合记忆归一化、逐头门控及相应的一阶反向，单 token 解码时直接读出历史记忆。局部注意力仍由 PyTorch SDPA 执行。每段先读取旧记忆，再按原顺序用 FP32 矩阵乘法与求和更新 M、z，保留跨段梯度。训练目标、权重格式、缓存布局和分段长度不变。指数函数和归约的舍入可能引入微小差异，自检使用相对 L2 阈值 BF16 `3e-3`、FP32 `3e-4`。

可选的单卡对照无需权重或数据，在 torch218 运行即可。

```bash
python -m infini_attention.bench_triton
```

该命令先核验数值，再比较单层 2,048-token 注意力的训练前反向（含激活重算）、预填，以及接近段末时的单 token 解码。报告预热后的中位耗时、CUDA allocated 峰值和加速比，范围不含线性投影、MLP、数据或通信。完整训练速度以作业日志为准。

## 旧版训练与评测入口

下列命令保留旧版 post-RoPE 记忆、2,000 步训练和旧权重。[旧版 8B 对照配置](https://github.com/HourunLi/LogKV/tree/a126a1b3a11262a5dea85c0416b57753a44e9c6f/exp/qwen8b-32k)

## ModelArts 使用现有 CPT 对齐 Ulysses 预算

在本分支根目录提交两个独立的纯评测作业，每个节点各执行一次相应命令。两条命令都只读已有的 Qwen3-8B Infini-Attention 权重。

```bash
# 六档长测，12 个阶段、109 个任务入口，每任务最多 100 条
bash majob.sh eval --ulysses long

# 32K 主评测，49 个 main 和 20 个 NIAH 入口，沿用完整样本集
bash majob.sh eval --ulysses main
```

启动器在 `/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/Infini-Attention/*/cpt` 查找正式导出，核对 8B 结构、训练配方、2,000 步、输入 token 总数和文件 SHA-256。只自动选择唯一通过校验的目录。没有或有多份时停止，日志列出候选。可显式设置 `INFINI_CHECKPOINT_DIR` 或 `INFINI_OUTPUT_ROOT` 下的 `cpt`，前者优先。所有 rank 核对同一目录和文件指纹。

两条命令固定任务范围和样本上限。六档普通 PPL 默认读 `$HF_HOME/long_ppl_data/emozilla--pg19-test`，书籍 PPL 默认读 `$HF_HOME/long_ppl_books_1m/emozilla--pg19`，每种最多选取 100 篇或本。可用 `LONG_PPL_DATA`、`LONG_PPL_BOOKS` 指定共享语料，或用同名变量加 `_1M` 单独指定 512K 和 1M 的语料。缺少合格文档时任务报错。SQuAD 最长 128K，InfiniteBench 最长 256K。长测和主评测各自包含协议规定的 32K 任务。

| 窗口 | Ulysses 预算（字节） | 评测段长 | Infini 分配（字节） | 满窗口压缩率 |
| --- | ---: | ---: | ---: | ---: |
| main 32K | 3,244,618,368 | 21,874 | 3,244,474,368 | 1.49× |
| 32K + 1,024 | 3,244,618,368 | 21,874 | 3,244,474,368 | 1.54× |
| 64K + 1,024 | 3,991,888,512 | 26,942 | 3,991,781,376 | 2.46× |
| 128K + 1,024 | 4,739,158,656 | 32,010 | 4,739,088,384 | 4.11× |
| 256K + 1,024 | 5,486,428,800 | 37,078 | 5,486,395,392 | 7.07× |
| 512K + 1,024 | 6,233,698,944 | 42,145 | 6,233,554,944 | 12.43× |
| 1M + 1,024 | 6,233,698,944 | 42,145 | 6,233,554,944 | 24.83× |

预算来自 [Ulysses 的 K48、P1024 hybrid 配置](https://github.com/HourunLi/LogKV/blob/4f39a5c16d5e81e4df080180648c3269fc59f2b2/exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k48_p1024_hybrid.yaml)，按单序列全部层的常驻缓存存储去重，排除共享 RoPE。先扣除 FP32 的 M 和 z 共 19,021,824 字节，再按每 token 的 BF16 K/V 占 147,456 字节向下取整。每个 rank 在首个请求前检查实际分配。满窗口压缩率使用同窗口的 dense BF16 KV 作分子。结果 JSON 的 `cache_budget` 记录目标与实配字节、两种压缩率、训练与评测段长。`kv_compression` 记录逐请求有效状态，显存峰值另计。

CPT 段长保持 2,048。仅评测时扩大局部注意力范围，记忆写入间隔随之增加，可能影响质量和速度。预填充仍默认每次 2,048 token。Ulysses 在这里提供预算参照，评测按样本并行。rank 0 构造任务并评分，其他进程只接收各自的请求。日志中的 `[mem]` 可用于查看生成和汇总阶段的主机内存。

默认输出在训练作业的 `evaluate/ulysses-k48-p1024-hybrid/` 下，主线分为 `main/`、`niah/`，长测分为 `long32k/main/`、`long32k/niah/` 等。可用 `INFINI_OUTPUT_DIR` 替换 `evaluate` 目录。主线默认端口 6000–6001，长测为 6000–6011。追加 `--print-config` 可预览任务和预算，追加 `--preflight` 可检查导出、离线 NLTK、GPU 和启动参数，评测数据在执行各任务时加载。

## ModelArts 一次提交训练和评测

选用上次 LogKV 的 CUDA / torch218 镜像与共享桶挂载，按当前作业分配 GPU，启动器读取 `MA_NUM_HOSTS` 和每节点卡数；2×8 时累积 8 次，4×8 时累积 4 次。使用本分支仓库根目录作为工作目录，每节点由 ModelArts 执行一次同一条启动命令：

```bash
bash majob.sh --pipeline
```

作业先实际执行 全部训练进程的 NCCL 求和，检查各节点的底模分片、tokenizer、ProLong 输入、共享输出和评测环境。主节点离线打开主线任务数据，并核查各档长测语料。已有兼容的 ProLong 缓存直接复用，只有缺缓存且原始语料可读时，主节点才在本次输出目录准备数据。所有节点完成 CPT，写出最终权重后，自动运行 32K 主线及 32K–1M 六档评测。任一阶段失败，全作业停止。单独使用 `bash majob.sh --check` 只执行预检，默认一键命令已包含它；预检可能生成数据集或分词缓存。

平台提供 `MA_NUM_HOSTS`、`VC_TASK_INDEX`、`MA_NUM_GPUS` 和主节点地址；沿用原作业的网络设置，节点间需能访问默认端口 6000–6002。每次输出根目录默认为 `/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/Infini-Attention/${MA_VJ_NAME}`（未设置作业名时使用 `qwen8b-32k`）。`cpt/` 为最终权重，`evaluate/` 为成绩。可用 `INFINI_OUTPUT_ROOT` 指定新的共享目录。训练已成功而仅需重跑评测时，设置 `INFINI_OUTPUT_ROOT` 为原作业根目录、`INFINI_OUTPUT_DIR` 为目标结果目录，然后运行原有的 `bash majob.sh`。

**下载与数据。** 启动器离线运行。共享桶已有原始 HF 格式的 Qwen3-8B-Base、ProLong 和完整评测资产，且镜像具备下述依赖时，无需下载模型、数据或安装 Infini-Attention 包。只有 LitGPT 的 `lit_model.pth` 时，需先补齐原始 HF 权重和 tokenizer。长测缺失的数据可在联网准备机按预检报告补齐，再挂载同一目录。

| 评测输入 | 沿用的 LogKV 默认路径 |
| --- | --- |
| HF_HOME | `/home/ma-user/work/bucket-pangu-green/lihourun/data/hf_cache` |
| 普通长文 PPL | `$HF_HOME/long_ppl_data/emozilla--pg19-test` |
| 32K–256K 书籍 PPL | `$HF_HOME/long_ppl_books/emozilla--pg19`，上限 100 本 |
| 512K/1M 书籍 PPL | `$HF_HOME/long_ppl_books_1m/emozilla--pg19`，上限 10 本 |

已导出的 `LONG_PPL_DATA`、`LONG_PPL_BOOKS`、`LONG_PPL_DOCS` 对所有档位生效。仅长两档使用了不同设置时，可以用 `INFINI_LONG_PPL_DATA_1M`、`INFINI_LONG_PPL_BOOKS_1M`、`INFINI_LONG_PPL_DOCS_1M` 指向上次对照的取值。普通 PPL 与书籍 PPL 各自都需要至少一篇经同一 tokenizer 分词后达到 1,048,576 token 的文档。上次只做了书籍 PPL 时，普通 PPL 的 1M 数据仍需实际核实；若无合格样本，预检会报出具体来源并停止。[LogKV 长测数据说明](https://github.com/HourunLi/LogKV/blob/a126a1b3a11262a5dea85c0416b57753a44e9c6f/docs/eval-512k-1m.md)

## 单独训练

共享底模目录需有原始 Hugging Face safetensors、config 和 tokenizer。优先复用 LogKV 已有的、tokenizer 指纹一致的 ProLong 32K LitData 缓存。默认路径见 [CPT 配置](configs/infini_cpt.yaml)。训练解释器需提供 PyTorch 2.11、Transformers 4.51.3、LitData 0.2.61 及项目依赖。可以通过 `INFINI_TRAIN_PYTHON` 指定单独准备的环境。

```bash
# 查看配置和预算，无需底模或 GPU
bash majob.sh --train cpt --print-config

# 仅在缺少既有 packed 数据时运行一次，输出到本项目的独立缓存
bash majob.sh --train prepare

# ModelArts 每节点一次。正式对照作业共 32 个进程
bash majob.sh --train cpt
```

默认从原始 HF 权重装载，各层只新增 32 个门控。全部 8,190,736,512 个参数参与训练。每条 32,769-token 数据块形成 32,768 个预测位置。全局 batch 128、每卡 batch 1、32 进程累积 4 次，共 2,000 步。使用 BF16、分层 FSDP、分段激活检查点和分块交叉熵。AdamW 的 betas 为 (0.9, 0.95)，eps 为 1e-8，衰减组为 0.1。前 100 步线性预热至 5e-6，此后按 LogKV 的零起始步号执行余弦计划，最低学习率为 3e-6。

可通过 `INFINI_QWEN_BASE`、`INFINI_PROLONG_DATA`、`INFINI_PROLONG_CACHE_ROOT`、`INFINI_OUTPUT_ROOT` 分别覆盖底模、原始数据、包含 `litdata_<指纹>_ctx32768` 的缓存父目录和共享输出根目录。需要多个训练节点看到相同路径。默认每 200 个优化器步及训练结束时保存模型分片、优化器和各 rank 的数据位置。恢复使用相同配方和 world size。最终导出目录为 `checkpoints/Infini-Attention/cpt`；`training.json` 含底模和产物的哈希、缓存索引、训练步数、实际 token、训练耗时和各 rank 峰值显存。

```bash
# 另设目录完成一个真实优化器步，沿用正式全局 batch；结果导出到 trial-1
INFINI_OUTPUT_ROOT=checkpoints/infini-smoke bash majob.sh --train cpt --steps 1

# 示例，显式从已完整写出的第 800 步续训
bash majob.sh --train cpt --resume checkpoints/Infini-Attention/step-800
```

## 分段与预算

训练和原有评测入口每段 2,048 token。在 Qwen 原有 Q/K 归一化和 RoPE 后，段内做因果 SDPA，所有查询只读取此前完整段的记忆。令 φ(x) = ELU(x) + 1。段末按 KV 组执行 M ← M + φ(K)ᵀ V，z ← z + Σφ(K)。同组 4 个查询头共享一份 M、z，各头独立计算 φ(Q)M / φ(Q)z，再与本段输出作门控混合。每头的记忆系数初始化为 sigmoid(−2)，可训练偏移量从零开始。CPT 梯度跨段传播，每个新训练样本或独立评测请求重新初始化记忆。

推理只持有当前段的精确 K/V 和每层 8 组 FP32 矩阵、归一化向量。原有入口在 batch 1、段长 2,048 时满额局部缓存 **288 MiB**，记忆 **18.140625 MiB**，总持久分配 **306.140625 MiB**，六档相同。报告分别给出实际有效的局部 KV 槽位、状态字节、持久分配字节、CUDA allocated/reserved 峰值。Dense 分母按同一批实际进入模型的 token 和 8B 的 36 层、8 个 KV 头、128 维计算。

## 离线评测

评测在既有 torch218 环境运行，依赖 lm-eval 0.4.11 和 datasets 4.8.4。使用 `INFINI_CHECKPOINT_DIR` 选择训练产物，`INFINI_OUTPUT_DIR` 选择独立结果目录。可复用 LogKV 的 HF_HOME、LONG_PPL_DATA、LONG_PPL_BOOKS、BABILONG_DIR、LONGBENCH2_DIR 和 INFINITEBENCH_DIR。完整运行需要对应档位的全部原始资产；任务缺失会报告错误。[数据与环境](docs/BASELINE_ENVIRONMENT.md)

```bash
bash majob.sh --print-config
LIMIT=1 EVAL_LENGTHS=none bash majob.sh configs/infini_eval.yaml boolq niah_single_1
# 每个节点一次，训练完成后运行
bash majob.sh
# 仅检查两档 RULER 长测
EVAL_MAIN=0 EVAL_LENGTHS=512k,1m EVAL_SUITES=ruler LIMIT=1 bash majob.sh
```

主线有 49 个 main 入口和 20 个 NIAH 入口，主线 NIAH 在 1K–32K 的六个长度运行。长测按固定计划对当次已执行的任务去重，每档窗口为目标长度加 1,024，默认每任务上限 100 条。RULER、BABILong、多轮 NIAH、长文 PPL、书籍 PPL 和 LongBench v2 覆盖六档。RULER 的 SQuAD 到 128K，InfiniteBench 到 256K。默认 YaRN 按目标长度相对 32K 的倍数设置，32K 保持原始 RoPE。评测只读指定 checkpoint。

计时与质量结果在各阶段的时间戳 JSON 中；`.summary.csv` 包含各任务和任务组的原始 metric、filter、stderr 与输入摘要，XLSX 包含速度与显存。质量比较使用相同任务、样本、prompt、tokenizer 和截断口径，另报双方的 GPU 小时。短任务可用同一批样本比较原始 dense Qwen、LogKV 和本方法的分数。1M 单针按实际保留 prompt 的 token 位置汇总前、中、后各三分之一及最前 10% 的正确数和样本数；被切掉的针单列。下例的输入是正式结果 JSON。

```bash
python -m infini_attention.report /path/to/logkv_result.json /path/to/infini_result.json > comparison.csv
python -m infini_attention.depth /path/to/1m_niah_result.json --tokenizer /path/to/qwen_tokenizer > depth.json
```

## 验证范围与来源

`python -m pytest -q tests/test_infini_attention.py` 检查原始权重迁移、关闭记忆后的段内 dense 对齐、独立公式重算矩阵、因果性、跨段分块、缓存重置、CPT 保存恢复及 lm-eval 的三种请求。开发机另外用双进程 CPU FSDP 验证了连续与断点恢复训练逐参数一致，用小型 BF16 模型完成 32K 前向与反向。在微型模型上使用正式的 1M 长文本 PPL 入口、合成留出文本和 RULER 单针生成任务，验证了打分、生成和位置统计。8B 在目标 GPU 的完整训练、质量、峰值显存和吞吐仍待实测。

- 方法采用原论文的 Linear 更新和逐头门控。第三方 Qwen1.5-MoE 实现提供算法参考，本文的 Qwen3 分组记忆、请求缓存和训练代码在本项目内实现。[论文](https://arxiv.org/abs/2404.07143) · [参考实现及固定提交](https://github.com/jlamprou/Infini-Attention/tree/3a86dd5c528f3cf9ecd231314338c5fac6f88dd1)
- 长测计划、任务定义和评测协议源自 Apache-2.0 的 niahLogKV；项目内已有评测器和 ProLong 读取器在本分支复用。CSV 汇总沿用本仓库 5e00e96 的报告实现，按新模型提供缓存字段。运行时使用本仓库私有模块和已安装的依赖。[固定评测版本](https://github.com/HourunLi/LogKV/tree/a126a1b3a11262a5dea85c0416b57753a44e9c6f) · [已有代码来源](lla_bench/SOURCES.md) · [许可证](LICENSE)
