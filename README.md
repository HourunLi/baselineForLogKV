# Log-Linear Attention × niahLogKV

默认配置使用作者发布的 **HAttention Mamba-2** 权重（825,465,312 个参数）和原配 tokenizer，接入 `niahLogKV` 的 lm-eval 流程。模型保留因果深度卷积、逐头选择性衰减、base-2 weak 层级矩阵状态、按输入计算的层级读出、门控 RMSNorm 和 SwiGLU。作者发布的 Gated DeltaNet 是另一套模型，本分支选用 Mamba-2 版本。权重、架构和 tokenizer 均与 Qwen3-1.7B-Base 不同。[来源及提交](lla_bench/SOURCES.md)

## Qwen3-8B Log-Linear V2 正式训练与长文本评测

在 `log-linear-attention` 分支根目录运行。建议在同一套 4 节点 × 8 张 A800 资源上分别提交 smoke 和正式训练作业，每个节点执行同一条命令一次。

先检查五阶段的训练资源。

```bash
bash majob.sh configs/lla_8b_v2_train.yaml --smoke
```

Smoke 从原始底模开始，按正式配方和完整 ProLong 选块计划，依次在 `align4k`、`align16k`、`align32k`、`kd`、`cpt` 各连续更新 3 步，共 15 步。每阶段使用同一个 AdamW，沿用正式全局 batch、梯度累积和该阶段前 3 步的学习率。阶段间传递更新后的参数并重建优化器。Smoke 不读取正式断点，不运行验证集，不保存或导出。看到 `[smoke] PASS 5 stages, 3 updates per stage` 后，单独提交方案 B 正式训练。

```bash
bash majob.sh configs/lla_8b_v2_train.yaml
```

正式训练成功导出 `cpt/training.json` 后，运行 32K、128K、256K、1M 四档长评。若训练时指定了 `LLA_V2_ROOT`，评测时沿用同一个目录。

```bash
bash majob.sh configs/lla_8b_v2_4.yaml
```

只补跑 64K 和 512K 时，使用同一份 V2 CPT 导出。

```bash
bash majob.sh configs/lla_8b_v2_64k_512k.yaml
```

所有命令沿用 torch218、原有离线路径与数据。正式训练与评测命令均支持追加 `--print-config` 预览。训练命令追加 `--preflight` 可只检查输入文件和容量，正式训练和 smoke 都会自动执行这一步。评测命令追加 `--preflight` 可预检评测权重和离线环境。原版 825M 和旧 8B 入口独立保留。

### 训练配方

从原始 Qwen3-8B-Base 迁移词嵌入、输出头、归一化、SwiGLU 与分组 Q/K/V/O 投影，36 层自注意力全部换为 Mamba-2 HAttention。每四个头中有一个采用覆盖 32–32,768 token 的多尺度衰减初始化。共享 Q、卷积与状态压缩使投影迁移仅为近似初始化。学生共 8,876,197,248 个参数，其中 2,195,420,544 个为 mixer 参数。论文应标注自训架构适配、蒸馏和额外训练量，作者发布的 825M 单独报告。

| 阶段 | 窗口 | 更新步数 | 独立 32K 块 | 输入 token | 训练目标 |
| --- | ---: | ---: | ---: | ---: | --- |
| align4k | 4,096 | 512 | 2,048 | 67,108,864 | 逐层相对 MSE |
| align16k | 16,384 | 128 | 2,048 | 67,108,864 | 逐层相对 MSE |
| align32k | 32,768 | 64 | 2,048 | 67,108,864 | 逐层相对 MSE |
| kd | 8,192 | 2,048 | 16,384 | 536,870,912 | 50% 全词表 KL 和 50% 下一词 CE，温度 1 |
| cpt | 32,768 | 4,000 | 128,000 | 4,194,304,000 | 下一词 CE |
| **总计** | | **6,752** | **150,528** | **4,932,501,504** | |

前三段使用冻结教师的各层输入与注意力输出，仅更新学生 mixer。KD 与 CPT 均训练学生全部参数，CPT 释放教师。采用 FSDP、FP32 主权重、BF16 自动混合精度、激活重计算与分块词表损失。每阶段重建 AdamW 和学习率计划。共享层、mixer、衰减与读出控制量的峰值学习率分别为 5e-6、5e-5、1e-4，预热后余弦衰减至峰值的 60%，全局梯度范数上限为 1。控制量免权重衰减且以 FP32 导出。每阶段结束在相同保留块的对应窗口检查逐层相对 MSE 或 CE、PPL。

### 输入、断点和费用

- 训练全局 batch 为 32，单卡 microbatch 为 1，按总卡数自动累积。总卡数必须整除 32。多机时每个节点使用相同卡数且至少 2 卡，新断点恢复时保留原卡数和分片拓扑。
- 根据原始 Qwen tokenizer 内容哈希，在 `/home/ma-user/work/bucket-pangu-green/lihourun/longcontext/prolong/data` 下选择 `litdata_<哈希>_ctx32768`。沿用 `LLA_QWEN_BASE`、`LLA_PROLONG_DATA` 或优先的 `LLA_PROLONG_CACHE_ROOT`。只读使用现有缓存，不重建分片。逐片核对实际尺寸、头部、索引，按每片 `dim // 32769` 求和，不拼尾块。该检查不扫描全部正文，也不判断原始文档内容重复。
- 固定种子 42 无放回分配训练块，再留 128 个不相交的验证块。最少 150,656 块，短窗口在同一块内依次切分。各 rank 按步数和全局序列位置直接读自己的块。语料不足、分片缺失或不完整都会在加载模型前停止。验证 token 不计入训练量。
- 默认共享目录为 `/home/ma-user/work/bucket-pangu-green/lihourun/baselineForLogKV/checkpoints/qwen8b-hattention-v2`。两条命令均可用 `LLA_V2_ROOT` 指向同一专用目录。不要并发写同一目录。每 800 步及阶段末轮换保存两份分片断点，阶段内保留 AdamW，阶段结束后只需恢复模型。按两份完整断点加导出权重估算约 215 GiB，建议至少预留 250 GiB。中断后重提训练命令，校验代码、依赖、底模、数据计划、卡数与配方后恢复最近的完整断点。最终导出中断可凭同一断点和导出标志重试，拒绝覆盖已发布的权重。
- `cpt/training.json` 记录权重、tokenizer、索引与选块哈希、阶段输入量、验证损失和阶段 GPU 小时。阶段计时包含验证及阶段内保存，未计作业启动、模型转换、断点加载、阶段末保存、最终导出和中断重算。实际计费以平台为准。

### A800 训练资源核查

V2 正式训练和 smoke 强制 `NCCL_IB_DISABLE=1`、`NCCL_NET=Socket`、`NCCL_NET_PLUGIN=none`。Gloo 用于 CPU 预检与 smoke 统计，各节点需能通过 TCP 互通。每进程的 OpenMP 和 BLAS 线程数为 1。教师权重从 safetensors 按分片逐张量移到目标卡。

多机使用 `HYBRID_SHARD`。4 × 8 时，节点内 8 卡分片，4 个节点上相同本地序号的卡同步梯度。全局范数只计一份梯度，全局损失仍计入全部样本。仅含全局 rank 0 的分片组写入断点，恢复时各组读取同一份快照。单机多卡沿用 `FULL_SHARD`。日志中的 `[V2]` 和 `[FSDP]` 显示设置和分组。

Smoke 在 rank 0 逐步打印 `[smoke] stage=...`。计时从读取批次到参数更新完成，两端同步 CUDA，`max_rank_seconds` 取各 rank 最大值。第 1 步包含 AdamW 状态初始化，可能还包含编译。每阶段的 `[smoke-summary] stage=... steps=2-3` 只统计随后两步，`mean_max_rank_seconds` 是两次单步耗时的均值，`global_tok_s` 是两步全局输入 token 总数除以两步耗时之和。模型加载和重新包装不计时。长期吞吐仍看正式训练日志。

第 2、3 步开始前分别重置显存峰值统计，保留分配器缓存和 AdamW 状态。`max_rank_peak_allocated` 和 `max_rank_peak_reserved` 分别为各卡中最大的张量与分配器保留显存峰值。KD 第 1 步的峰值还覆盖全参数训练前的重新包装。`rank0_rss` 和 `max_rank_rss` 给出步末进程内存，`peak_rss` 为进程启动以来的历史峰值。`rank0_cgroup_current` 和 `max_rank_cgroup_current` 分别为 rank 0 所在容器的当前用量及所有可读容器用量的最大值，不可读时显示 `n/a`。汇总行给出后两步的显存峰值和两次步末 CPU 内存读数的最大值。

每个节点的本地 rank 0 打印 `[preflight]`。先对照各节点最后完成的阶段和最早报错的 rank。`peak_rss_bytes` 是单进程历史峰值。系统支持时还会显示当前进程 `rss_bytes`、容器用量 `memory.current`、上限 `memory.max` 和累计 `oom_kill`。比较同一作业中计数的增量。只看 NCCL 重试或 watchdog 超时无法判定内存不足。单独运行 `--preflight` 只检查本地输入，不测试跨节点通信或实际模型加载。

正式命令自动打印每阶段首步、每 10 步及末步的统计。`global_tok_s` 是本次启动以来该阶段的全局训练输入吞吐，含数据读取及期间的断点写入。`peak_allocated` 和 `peak_reserved` 分别是各 rank 中最大的阶段 CUDA 张量峰值与分配器保留峰值。`local_peak_rss` 是打印日志的 rank 0 进程历史峰值，`max_rank_peak_rss` 是最大单进程历史峰值，整节点用量另看 ModelArts。`[saved]` 和 `[export]` 记录落盘后的峰值。阶段验证结束时的快照写入 `training.json`。

以下为 PyTorch 路径在 `eb42af7` 相对 `36f1a3c` 的本地估计，未包含 Triton 临时张量。单层数据来自 PyTorch 2.11 FakeTensor 与 MemTracker，在 8B 形状下追踪 BF16 自动混合精度前反向。统计没有覆盖 CUDA 工作区、通信、分配器碎片及完整模型，不能据此保证整卡不会 OOM。

| 32K 组件 | 之前 | 当前 |
| --- | ---: | ---: |
| 逐层对齐期间额外复制的冻结 BF16 参数 | 12.44 GiB | 0 GiB |
| 逐层对齐的单个 mixer 与相对 MSE 峰值 | 16.72 GiB | 8.52 GiB |
| CPT 单个解码层的前反向峰值 | 22.18 GiB | 13.98 GiB |
| rank 0 导出时的权重暂存 | 33.07 GiB | 单分片最大 1.86 GiB，另加序列化开销 |

- 32K CPT 的参数、梯度及两份 AdamW 矩按 FP32 估算，4 × 8 混合分片按节点内 8 卡分摊，每卡约 16.53 GiB。原 32 卡全分片对应约 4.13 GiB。36 层 BF16 残差输入约 9 GiB。各项峰值时刻不同，不能据此直接推算整卡峰值。
- 对齐只读共享教师的 BF16 存储，进入全参数训练时转成学生独立的 FP32 主权重。恢复 CPT 仍校验原始底模，省去每个 rank 加载教师。教师使用 PyTorch 融合 SDPA，禁用可能展开 32K 全矩阵的 math 后端。
- 32K 递归按 2,048 token 分组重算中间量，保持跨组状态与梯度连续。词表投影分块次序和 FP32 梯度累积不变。两处优化只用于一阶训练。重算会增加部分计算量，整机速度以作业日志为准。
- 可按原卡数从 `36f1a3c`、`eb42af7`、`12fc039`、`00747ab` 和 `c03f2e8` 的同配方全分片断点恢复。仍校验原始源码指纹、底模、ProLong 选块、依赖版本和卡数。新断点还校验分片拓扑。不要在同一目录同时运行两个训练作业。

### V2 在 A800 上的 Triton 路径

原命令默认使用 `LLA_TRITON=auto`。在 SM80 上，每个进程先用独立随机张量对照 PyTorch，检查前向、五个输入梯度、预填、单 token 解码与有效缓存层。所有 rank 自检通过且 Triton 版本一致后打印 `[LLA V2] triton-… SM80 self-check passed`。若缺少 Triton、设备不匹配或自检未通过，全组会打印原因并使用 PyTorch。`LLA_TRITON=1` 要求自检通过，`LLA_TRITON=0` 可复测原路径。已开始更新真实状态后，错误会直接终止作业。训练记录和三档评测预算中会记录所选后端。

融合针对 V2 的单序列、8 组 Q/K、32 个值头和 128 维状态。完整的 128-token 块融合局部权重、跨块读出与二进制进位，包含一阶反向。批量矩阵乘法沿用 FP32，最多合并 16 个块，未对齐的边界仍用原路径。单 token 解码就地更新同一份 FP32 层级缓存。归约顺序和指数计算允许浮点舍入差异。自检的相对 L2 阈值为 FP32 `2e-4`、BF16 `3e-3`。批处理会额外暂存当前组的有效层矩阵和分级读出，常驻状态预算不变。

可选单卡核验无需下载权重。下列命令对比 32K 单层注意力的前反向、预填和后续 32 次解码，检查输出及梯度，预热后报告中位耗时、峰值 allocated 和加速比。整机吞吐仍以正式作业为准。

```bash
python -m lla_bench.bench_triton
```

### V2 长评任务和预算

四档长评覆盖 RULER、BABILong、文档 PPL、书籍 PPL、Turns、LongBench2 和 InfiniteBench，每个任务上限 100 条。`ruler_qa_squad` 最高跑到 128K，InfiniteBench 最高跑到 256K。32K、128K、256K、1M 分别有 19、19、18、17 个任务入口，共 73 个，结果默认写至 `results/qwen8b-hattention/v2-p3-4`。

64K 和 512K 补评覆盖各自支持的全部任务，分别有 19 和 17 个入口，每个任务上限 100 条。结果默认写至 `results/qwen8b-hattention/v2-p3-64k-512k`。

只需原有 32K、256K、1M 三档时，仍可运行 `bash majob.sh configs/lla_8b_v2_3.yaml`，结果默认写至 `results/qwen8b-hattention/v2-p3`。三套配置沿用相同的样本、提示、生成和评分设置，只接受通过 V2 完整训练记录和权重校验的导出，不启动训练或独立 main 评测。

模型训练 16 个读出层级，超出训练长度时重复最后一级读出参数。实际常驻矩阵与卷积历史按分配字节统计，以 Ulysses P3 K24/P2048 为上限，不扩容凑满预算。

| 评测长度 | 含生成余量的窗口 | P3 上限（字节） | V2 按几何尺寸计算（字节） |
| --- | ---: | ---: | ---: |
| 32K | 33,792 | 3,233,008,512 | 1,209,729,024 |
| 64K | 66,560 | 3,984,425,856 | 1,285,226,496 |
| 128K | 132,096 | 4,731,709,824 | 1,360,723,968 |
| 256K | 263,168 | 5,474,874,240 | 1,436,221,440 |
| 512K | 525,312 | 6,222,144,384 | 1,511,718,912 |
| 1M | 1,049,600 | 6,222,144,384 | 1,587,216,384 |

## 作者发布的 825M 权重与三档长评

联网准备机在本分支根目录执行一次，约 3.30 GB。下载器通过固定版本和逐文件 SHA-256 验证 Mamba-2 权重、模型配置及原配 tokenizer，无需训练或安装第三方内核。

```bash
python -m lla_bench.download checkpoints/hattention-mamba2 --verify-ssl
```

权重按固定的 16 段下载到目标目录，默认并行 4 个进程。小文件依次下载。`--workers` 可选 1 至 16，设为 1 时使用单流。若镜像不支持 Range 或返回的字节范围有误，下载器会自动退回单流。

需要覆盖已有文件时，下面的命令使用 8 个进程，从头下载全部 7 个文件，跳过本地缓存、旧分片和 `.part`。每个文件单独校验通过后才覆盖原件。发布期间请勿在同一目录并发下载或启动评测。

```bash
python -m lla_bench.download checkpoints/hattention-mamba2 --workers 8 --force --verify-ssl
```

未指定 `--force` 时，下载器先核对目标目录和本地 Hugging Face 缓存（`HF_HUB_CACHE`、`HUGGINGFACE_HUB_CACHE`、`$HF_HOME/hub` 依次优先）。仅复用与固定版本 `29374fe` 的大小和 SHA-256 都一致的内容。缺失文件从 `https://hf-mirror.com` 请求，忽略 `HF_ENDPOINT`，只跟随镜像站内跳转和带签名的 Hugging Face CDN 链接，包括 `us.aws.cdn.hf.co`。若镜像返回指向 `huggingface.co` 原站的 308，下载器会停止。此时可在能正常访问该镜像和签名 CDN 的准备节点执行同一命令，再复制完整目录。

默认校验 TLS。平台代理使用自签 CA 时，优先将 `REQUESTS_CA_BUNDLE` 指向受信任的 PEM 证书包。显式使用 `--no-verify-ssl` 会关闭服务器身份校验，存在中间人风险。所有模式均强制校验文件 SHA-256。

下载中断后请保留原目录中的隐藏分片和 `.part` 文件。执行 `python -m lla_bench.download checkpoints/hattention-mamba2 --workers 8 --verify-ssl` 可按分片字节进度续传，单流回退失败也会保留分片。每次使用 `--force` 都会重新开始。遇到 403 会回镜像刷新地址，429 按 `Retry-After` 等待，网络中断和临时服务错误最多重试 5 次。

分片按顺序计算整文件 SHA-256，核对无误后复制到正式路径，兼容不支持重命名的桶挂载。除正式文件外，通常需为分片再预留约 3.30 GB，合计约 6.61 GB。如果已有正式文件未通过校验，默认停止并保留原件，请确认后使用 `--force` 重新下载。

将该目录整体复制到离线作业相同位置，或用 `LLA_NATIVE_DIR` 指定所有节点可见的模型目录。ModelArts 每节点只启动一次。正式评测只跑 32K、256K、1M，各档按原顺序先长文任务再 RULER，共 54 个入口，每任务最多 100 条，无独立 main。启动时每节点按内容复核七个固定文件，允许拷贝导致时间戳改变。阶段间若文件身份变化则停止。

```bash
bash majob.sh configs/lla_825m_3.yaml
```

可先做 4K、8K、16K 校准，使用原生模型的六项检索任务，与论文表 4 的任务类型对应。样本生成、评分仍沿用本项目协议。

```bash
bash majob.sh configs/lla_825m_calibration.yaml
```

两条命令可追加 `--print-config` 预览或 `--preflight` 检查权重、离线 NLTK 与启动条件。实际数据在进入任务时读取。两套预设各有独立结果目录，位于 `${LLA_OUTPUT_DIR:-results/hattention}/native-825m-p3` 和 `native-825m-calibration`。旧 `configs/lla_3.yaml` 保留给 Qwen 学生。新预设不继承学生权重、问题生成 tokenizer 或部分任务开关。

- 模型为 21 层、32,000 词表、15 级读取权重。使用原配 tokenizer，BOS=1，EOS=2。权重加载后转 BF16，矩阵状态为 FP32。训练长度 16K，三档长评均属外推，继续沿用最深层读出系数，未加 RoPE 或 YaRN。
- 三档常驻状态预计为 529,041,408 / 628,131,840 / 694,192,128 B，按运行时底层存储校验。P3 K24/P2048 上限为 3,233,008,512 / 5,474,874,240 / 6,222,144,384 B。新预设使用 Qwen3-8B 同窗 BF16 K/V 作为共同资源分母，区别于原有通用 1.7B 参考入口。该模型与 Qwen 的权重、参数量、tokenizer 均不同，需单列公开模型的成绩。
- 长文数据路径及 1M 覆盖变量同下文学生长评。使用原配 tokenizer 单独筛选 PPL 文档。100 是上限，可选文档数视原始语料而定。实测公开 emozilla/pg19-test 快照的 100 篇中，仅 1 篇达到该 tokenizer 的 1M 阈值。核对本地实际样本数，缺数据时不要自动换源。跨 tokenizer 比较优先核对相同原文和计分字节范围。

## 旧版 Qwen3-8B 学生模型按 Ulysses 预算评测

在 ModelArts 仓库根目录任选一条命令，每个节点执行一次。各命令只评测已有的 32K CPT 学生，启动时检查训练阶段、文件 SHA-256、模型结构和离线 NLTK 数据。默认读取 `/home/ma-user/work/bucket-pangu-green/lihourun/baselineForLogKV/checkpoints/qwen8b-hattention/cpt`。可用 `LLA_STUDENT_ROOT` 指定其父目录，或用 `LLA_CHECKPOINT_DIR` 直接指定 CPT 目录，后者优先。

```bash
# 只跑 32K、256K、1M 长评，每任务最多 100 条，6 个阶段共 54 个入口
bash majob.sh configs/lla_3.yaml

# 六档独立长评，每任务最多 100 条，12 个阶段共 109 个入口
bash majob.sh eval --ulysses long

# 32K 主评测，49 个 main 入口和 20 个 NIAH 入口，无额外样本上限
bash majob.sh eval --ulysses main
```

长评覆盖 BABILong、文档 PPL、Books PPL 曲线、多轮 NIAH、LongBench v2、InfiniteBench（至 256K）和 RULER（SQuAD 至 128K）。主评测的 NIAH 使用 1K、2K、4K、8K、16K、32K。同一长度先运行 main 再运行 NIAH，缺失必需数据或任一阶段失败即停止。三条命令均可追加 `--print-config` 预览，无需权重。使用 `--preflight` 检查权重和启动环境，评测数据在实际任务加载时检查。

文档 PPL 和 Books 分别默认读取 `$HF_HOME/long_ppl_data/emozilla--pg19-test` 和 `$HF_HOME/long_ppl_books_1m/emozilla--pg19`，可用 `LONG_PPL_DATA` 和 `LONG_PPL_BOOKS` 覆盖。512K、1M 优先读取对应的 `_1M` 覆盖值。输出位于 `${LLA_OUTPUT_DIR:-results/qwen8b-hattention}/ulysses-k48-p1024-hybrid/`，长评写入 `long<长度>/{main,niah}`，主评测写入 `main` 和 `niah`。从 `MAIN_EVAL_MASTER_PORT`（默认取 `MASTER_PORT` 或 6000）起，三档长评使用连续 6 个端口，六档长评使用 12 个，主评测使用 2 个。

### 常驻状态预算

Ulysses K48/P1024 Hybrid 的实际分配字节为上限。两种压缩率均用同窗口的 Qwen3-8B BF16 K/V 字节数（每位置 147,456 字节）除以各自的常驻字节数。长评窗口含 1,024 个生成位置。原生 HAttention 使用 36 层 FP32 层级矩阵和 BF16 卷积状态，保留 16 个训练读出级别，超长时沿用最深层读出，无 RoPE 或 YaRN。以下每序列分配量按模型形状计算，评测时在每个 rank 上核对缓存底层存储。未用空间留空。

| 评测 | 窗口 | Ulysses 上限 B | HAttention 分配 B | 参照压缩率 | HAttention 压缩率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| main | 32768 | 3244618368 | 1209729024 | 1.49× | 3.99× |
| 32K | 33792 | 3244618368 | 1209729024 | 1.54× | 4.12× |
| 64K | 66560 | 3991888512 | 1285226496 | 2.46× | 7.64× |
| 128K | 132096 | 4739158656 | 1360723968 | 4.11× | 14.31× |
| 256K | 263168 | 5486428800 | 1436221440 | 7.07× | 27.02× |
| 512K | 525312 | 6233698944 | 1511718912 | 12.43× | 51.24× |
| 1M | 1049600 | 6233698944 | 1587216384 | 24.83× | 97.51× |

每份结果 JSON 的 `cache_budget` 记录上限、常驻字节、剩余字节和两种窗口压缩率。按样本实际长度计算的活跃状态、常驻占比和 CUDA 峰值分别见 `kv_compression.summary`、`kv_compression.common_byte_budget` 和 `inference_metrics`。

## Qwen3-8B 转换、蒸馏与 32K CPT

这一入口复用 Qwen3-8B-Base 的 tokenizer、embedding、36 层 RMSNorm 和 SwiGLU、最终 RMSNorm 与 LM head。每层替换一个原生 Mamba-2 HAttention mixer，宽度 4096、32 头、8 组、状态及值维度均为 128。转换后模型有 8,876,197,248 个参数，其中 mixer 有 2,195,420,544 个。新 mixer 独立初始化，输出投影从零开始。32K 有 16 个可训练读出级别，超长时复用当前 token 对最深已训练级别的读出权重。

ModelArts 默认使用已有的 `/home/ma-user/anaconda3/envs/torch218/bin/python`，启动时打印实际解释器。共享环境直接运行仓库代码，无需安装项目或训练 extra。独立管理的训练环境可用 `LLA_TRAIN_PYTHON` 指定。参照栈为 PyTorch 2.11.0+cu128、Transformers 4.51.3 和 LitData 0.2.61。教师走 PyTorch SDPA，学生使用项目内的 PyTorch HAttention，多卡由 torchrun、NCCL 和 FSDP 分片。[服务器环境清单](docs/BASELINE_ENVIRONMENT.md)

```bash
bash majob.sh --pipeline
```

ModelArts 的默认 pipeline 将学生权重保存在共享目录 `/home/ma-user/work/bucket-pangu-green/lihourun/baselineForLogKV/checkpoints/qwen8b-hattention/`。多节点启动时先检查其他节点能否读取节点 0 新写的文件。旧作业目录中仍可见的相应 CPT、蒸馏或转换产物按阶段优先级迁入共享目录并核对文件摘要，原文件保留。

验证保存与恢复时可运行 `bash majob.sh --pipeline --cpt-steps 10`。试跑复用已有蒸馏产物，权重保存到学生目录的 `cpt-10-steps/`，评测结果写入结果目录的同名子目录。再次提交相同命令会校验试跑产物并从评测继续。

重跑同一条 `bash majob.sh --pipeline` 即可。节点 0 优先校验 CPT 的文件哈希、权重结构、训练配置与完成步数，通过后所有节点直接进入评测。仅有完整蒸馏产物时，检查训练缓存后继续 CPT；已有产物校验失败时保留目录并报错。学生输出目录应在所有节点可见。


ModelArts 提交一次作业，每个节点执行上面同一条命令。首节点转换权重、复用或准备 ProLong 缓存并做单卡 32K 试跑。随后所有节点依次参与蒸馏、32K CPT 和学生评测。阶段之间同步，任一节点返回错误，作业失败退出。多节点需要各节点可见的共享学生目录与数据目录，并开放额外的协调端口 `MASTER_PORT + 2`（默认 6002）。评测自动读取本次 `LLA_STUDENT_ROOT/cpt`。整条流水线从新的学生目录开始；已有成功产物时，可用下列单阶段入口从失败处继续。

```bash
bash majob.sh --train convert
# 已有匹配的 ProLong 32K 缓存可直接使用；仅有原始数据时运行下一行。
# bash majob.sh --train prepare
bash majob.sh --train probe
bash majob.sh --train distill
bash majob.sh --train cpt
bash majob.sh configs/qwen8b_hattention_eval.yaml
```

- **数据与路径。** 默认读取 [训练配置](configs/qwen8b_hattention_train.yaml) 指定的共享原始权重、数据和以 tokenizer 指纹命名的 32K LitData 缓存。可用 `LLA_QWEN_BASE`、`LLA_PROLONG_DATA`、`LLA_STUDENT_ROOT` 覆盖。缺少共享缓存时，`prepare` 将原始数据打包到学生输出目录的 `prolong_cache/`，训练自动读取。也可通过 `LLA_PROLONG_CACHE_ROOT` 指定包含 `litdata_<指纹>_ctx32768/` 的父目录。两种训练均从 32769-token 的块取数据，文档分词使用 `bos=False, eos=True`。CPT 将末尾 token 用作移位标签。
- **蒸馏。** 每个 32K 块切成八段连续 4K 输入。冻结原始 Qwen 教师及学生复用的主干。每层用同一份教师 pre-attention RMSNorm 输出，拟合教师经过输出投影、进入残差前的注意力输出。每层 MSE 除以教师输出的均方值，再对所有层取平均。初始配方为全局 batch 32、100 步、学习率 3e-4，共 13,107,200 输入 token。
- **CPT。** 从 `distill/` 加载学生，全参数做 next-token 交叉熵。默认全局 batch 32、1,200 步，共 1,258,291,200 输入 token。每卡 micro-batch 1，多卡 FSDP 分片；按实际 world size 累积梯度。默认 100 步 warmup 至 5e-6，余下步数余弦下降至 3e-6。训练使用 block 激活重算和分块词表投影。
- **试跑与成本。** `probe` 在一张卡上从转换权重取第一个真实 block，使用 32K 样本、冻结的 embedding 和 LM head 完成一次交叉熵更新，打印耗时与峰值 allocated/reserved 显存。这个数值只覆盖单层。训练预览用 `bash majob.sh --train cpt --print-config`，缩短蒸馏或 CPT 可加 `--steps 1`。使用独立输出根目录做试跑，每阶段成功后原子发布 checkpoint，重跑时会校验已有阶段的 SHA-256、权重结构与运行配置。校验通过即跳过该阶段，残缺或不匹配时停止并保留原文件。阶段内部中断需从上一阶段产物重新运行该阶段。
- **平台与结果。** 蒸馏和 CPT 每节点启动一次 `majob.sh`；转换、准备和单卡试跑仅在首节点执行。每个学生 checkpoint 包含模型、tokenizer、源权重与产物哈希、阶段记录。最终产物分别保留蒸馏和 CPT 的训练 token 与 GPU 小时。训练记录另含实际步数、token 数、各 rank 的输入流摘要、时间和峰值显存。评测默认读取 `checkpoints/qwen8b-hattention/cpt`，自定义根目录时设置 `LLA_CHECKPOINT_DIR="$LLA_STUDENT_ROOT/cpt"`。沿用分支的 32K 主线与六档长测；学生单独标记，dense KV 分母按 Qwen3-8B 的 36 层、8 个 KV 头、每头 128 维计算。所有长测使用同一个 32K CPT checkpoint。

本地使用微型 Qwen3 在 Python 3.12 CPU 环境复测了服务器对应的 PyTorch 2.11.0、Transformers 4.51.3、LitData 0.2.61、Hugging Face Hub 0.36.2 和 Safetensors 0.7.0。单进程与双进程 FSDP 均跑通蒸馏、CPT 和导出，评测适配器完成了一次打分和生成。宽度 16 的单层通过 32,768-token 前向、反向和参数更新。8B 权重、CUDA/NCCL 资源开销及 1M 任务得分仍需目标平台实测。

## 启动

在仓库根目录使用服务器的 `torch218`。评测协议使用 `lm-eval==0.4.11` 和 `datasets==4.8.4`。模型通过 PyTorch 执行，无需安装 Flame、FLA、causal-conv1d 或 mamba-ssm。

```bash
source scripts/hattention_env.sh
export LLA_CHECKPOINT_DIR="$PWD/checkpoints/hattention-mamba2"
export LLA_OUTPUT_DIR="$PWD/results/hattention"

# 在能联网的节点执行一次。约 3.30 GB，下载后按固定 revision 校验所有文件。
python -m lla_bench.download "$LLA_CHECKPOINT_DIR" --verify-ssl

# 下载期间每 5 秒打印已下载 MiB、百分比、最近速度及预计剩余秒数。最后一行显示本次传输的平均速度。

# 检查实际任务、长度和分阶段去重后的清单
bash eval.sh --print-config

# 主线与 NIAH 各做少量样本，使用同一个原生模型
LIMIT=1 EVAL_LENGTHS=none bash eval.sh configs/hattention.yaml boolq niah_single_1

# 全量主线 + 32K、64K、128K、256K、512K、1M 六档长测
bash majob.sh

# 只跑两档指定长测，每个任务取两条
LIMIT=2 EVAL_MAIN=0 EVAL_LENGTHS=512k,1m EVAL_SUITES=ruler,turns bash eval.sh
```

每个节点启动一次 `majob.sh`。启动器使用平台的节点、rank、主机地址和可见 GPU 数，按 main/NIAH 两阶段运行。评测离线；原生模型和 tokenizer 从同一个检查点目录读取，输出目录可单独指定。任务显式点名时缺少数据会报错。默认清单中的可选任务沿用参考分支规则并记录跳过原因。完整七类数据都已经准备好时，可显式设置 `EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2,infinitebench` 来要求所有适用套件运行。

## 数据

默认 `HF_HOME` 为 `/home/ma-user/work/bucket-pangu-green/lihourun/data/hf_cache`。启动器按参考实现设置 hub、datasets、RULER、NLTK、BABILong 和 LongBench v2 路径及 CUDA/NCCL 环境。下方数据准备脚本沿用 `niahLogKV/unused` 的普通文件、requests、429 重试和完整性检查，可用 `--verify-ssl` 开启证书验证。模型下载器的镜像和证书策略见上文。

```bash
source scripts/hattention_env.sh
python -m lla_bench.unused.fetch_long_eval_data \
  --lengths 32k,64k,128k,256k,512k,1m --longbench2 --infinitebench \
  --ppl-hub emozilla/pg19-test --ppl-books-hub emozilla/pg19 \
  --tokenizer "$LLA_CHECKPOINT_DIR"
```

如 LogKV 已有同一批原始数据，直接复用其路径。下载示例中的 PG19 来源应与对照实验的语料选择一致；如已有独立留出语料，使用 `--ppl-data` 和 `--ppl-books-data`。512K、1M 共用至少 1,048,576 token 的文档池，按两侧实际合格数量报告。参照实验设置了 `LONG_PPL_DOCS` 时，两边取相同值。根据下载摘要导出 `LONG_PPL_DATA` 和 `LONG_PPL_BOOKS`，让两个模型读取相同的语料来源。依赖 tokenizer 的长度筛选、PPL 文档选择与 RULER 提示生成使用各模型自己的 tokenizer。比较时保留实际文档、输入长度和截断记录。每 token PPL 和 tokens/s 都受分词粒度影响；比较 bits/byte 时也要核对被打分的文本后缀。

```bash
# 已导出共享数据路径时，在评测环境检查六档原始文件和可用文档
python -m lla_bench.unused.check_long_eval_data \
  --lengths 32k,64k,128k,256k,512k,1m --tokenizer "$LLA_CHECKPOINT_DIR"

# 多节点可提前在 CPU 上生成 512K/1M 的 RULER 数据
python -m lla_bench.unused.prepare_ruler_datasets --lengths 512k,1m \
  --tokenizer "$LLA_CHECKPOINT_DIR" --samples 100
```

## 评测口径

32K 主线沿用固定参考版本的通用评测、LongBench v1/E、32K 多轮问答与书籍 PPL，并保留多种单针、多针、词值针与提示变体。长测按参考计划保留每档 1,024 个生成位置、默认每任务 100 条、已测任务去重、停止字符串、选项对数似然和评分聚合。

| 长测套件 | 适用长度 |
|---|---|
| RULER | 六档。SQuAD 子任务到 128K。512K/1M 使用参考分支的扩展生成协议 |
| BABILong、LongBench v2、多轮 NIAH、长文本 PPL、书籍 PPL 曲线 | 六档 |
| InfiniteBench | 32K、64K、128K、256K |

作者代码的训练配置为 **16,384 token、15 级读出**。超出此范围时继续执行二进制进位，每个新增层级使用当前 token 对最深已训练层的读出权重。结果 JSON 记录 `level_extrapolation=share_deepest_trained_lambda`。SSM 没有旋转位置编码，YaRN 只适用于对照侧。六档目标窗口均超过作者的训练配置。每个请求按实际进入模型的 token 数记录 `extrapolated_read_levels`，运行汇总给出实际越过训练层级的请求数。

评测直接在终端打印任务得分、压缩和速度，详细结果保存在 JSON 中。速度包含 TTFT、prefill/decode 吞吐、每 token 解码耗时、生成及打分吞吐。CUDA 峰值同时记录 allocated/reserved，使用相同的请求同步及重置边界。PyTorch 实现的数值顺序和速度与作者的融合 CUDA/Triton kernel 有差异。

## 论文汇总表

`lla_bench.summary` 沿用参考版本的表头、指标映射和分组平均。可同时读两个模型的运行日志或带时间戳的结果 JSON，每行一个模型、共 458 列。六档 RULER、BABILong、LongBench v2、多轮问答、PPL 曲线及支持长度内的 InfiniteBench 都有独立列。仅传同一实验的文件，未测项目留空。和参考实现一样，各组平均按可用项计算，小样本或缺项结果需要在组间比较前核对覆盖范围。

```bash
# 各自将完整评测的 stdout/stderr 存为日志后
python -m lla_bench.summary --model HAttention hattention.log \
  --model LogKV logkv.log --output comparison.csv
```


完整 JSON 保留逐任务指标、分组、标准误及资源明细。单条日志包含样本编号，可关联打分、截断和缓存明细。

同一命令可以从两侧的完整结果重新导出这些指标。参数使用带时间戳的结果 JSON，每次读取一个文件。相同窗口和阶段的结果应对照其 `inputs/text_set_sha256`，该摘要取自 lm-eval 的文档编号、filter 和文档、提示、答案哈希。摘要不同的两组结果可作任务级比较，逐样本比较需要相同输入；分词和截断还需结合实际长度明细。

```bash
python -m lla_bench.report /path/to/logkv/eval_results_TIMESTAMP.json \
  /path/to/hattention/eval_results_TIMESTAMP.json > comparison.csv
```

需要对照完全相同的 RULER 原始文本时，可以把 `LLA_NIAH_DATA_TOKENIZER_DIR` 设为 LogKV 实际使用的本地 Qwen tokenizer 目录。这个选项只改变独立 NIAH 阶段的样本构造。模型前向仍用作者的 tokenizer，结果的 `metadata.pretrained` 和 `tokenizer_dir` 分别记录两个路径。两边用同一套语料、协议、长度、随机种子和样本数，并核对文本摘要。按 Qwen 分词构造的题目经原生 tokenizer 编码后可能触发截断。PPL 和 main 阶段的多轮任务维持默认协议。

## 同预算比较

矩阵状态没有逐 token KV 条目，对应的 `kv_retention_ratio`、`kv_saving_ratio`、`kv_compression_factor` 均为 null。每次请求结束时记录真实转入模型的 token 数、占用的矩阵数及卷积历史字节。分配预算在 `cache_budget.persistent_cache_bytes`。另存 `live_state_byte_ratio`、节省比例和压缩倍数，分母为相同 token 数下 Qwen3-1.7B 的 dense BF16 K/V（28 层、8 个 KV 组、维度 128）。汇总采用字节总和之比。实现先读后进位，已占用矩阵数会在二次幂边界下降。整卡峰值另受模型权重、激活、工作区和 allocator 影响。

两侧都能直接计算 `common_byte_budget.allocated_byte_ratio`。令 B 为每请求复用的持久缓存字节数，N 为请求数，T 为各请求实际进入模型的 token 数之和。该比值为 `N × B / (T × 114688)`，分母按 batch 1、Qwen3-1.7B dense BF16 KV 计。短请求也持有预分配缓冲，比例可以超过 1。与训练框架、tokenizer 无关的绝对比较使用同一配置窗口的 `persistent_cache_bytes`。

下表以 batch 1、BF16 模型和卷积历史、FP32 矩阵状态计。数值来自 CPU 上的持久缓冲尺寸，单位 MiB。默认参考为固定提交的 `eval_full_word_first.yaml`。最后两列给出**一组跨六档固定**的 LogKV 参数，便于另跑同预算对照。保留 P=1024、K=12，设置 `log_kv_B=26`、`log_kv_recent_size=512`、`log_kv_prefill_block=512`、`log_kv_semantic_flush_granularity=512`。该配置需要在 LogKV 侧重新评测，旧质量分对应原预算。

| 长测 | HAttention | 默认 LogKV | 固定同预算 LogKV | HAttention 相对同预算差 |
|---|---:|---:|---:|---:|
| 32K | 504.53 | 1937.75 | 494.66 | +2.00% |
| 64K | 536.03 | 2113.54 | 531.52 | +0.85% |
| 128K | 567.53 | 2292.16 | 554.21 | +2.40% |
| 256K | 599.03 | 2473.62 | 595.32 | +0.62% |
| 512K | 630.53 | 2657.91 | 639.27 | -1.37% |
| 1M | 662.03 | 2845.04 | 664.79 | -0.42% |

```bash
# 重算全部窗口，并可查看各档独立最接近的 B/recent 候选
python -m lla_bench.budget --model-config "$LLA_CHECKPOINT_DIR/config.json" --match-logkv

# 也可读取当前实验实际产出的 LogKV JSON，指定该次运行的模型窗口
python -m lla_bench.budget --model-config "$LLA_CHECKPOINT_DIR/config.json" \
  --window 1049600 --reference-json /path/to/logkv/eval_results.json
```

同预算复评配置在 `configs/logkv_word_first_matched.yaml`。将此文件复制到 **LogKV 的 niahLogKV 分支** `exp/qwen1.7b-32k/`，与 `eval_full_word_first.yaml` 同目录。在 LogKV 仓库执行下面的命令，沿用该实验的 checkpoint、任务和数据，为新预算单独出分。

```bash
bash eval.sh exp/qwen1.7b-32k/logkv_word_first_matched.yaml
```

LogKV 的动态有效槽位还取决于输入和路由。上表匹配持久分配，实际峰值及任务质量应直接读取同硬件、同任务两侧的输出。

## 验证

`python -m pytest -q tests/test_native_hattention.py` 检查门控因果定义、任意 prefill 分块、跨层级进位、逐 token 解码、重置与字节计数。本分支开发时还用作者公开权重、原配 tokenizer、上游 `make_masked_H_matrix` 做了独立 FP32 前向核对；7 个位置共 224,000 个 logits，最大绝对误差 7.63e-6。CPU 小型状态流覆盖 1,049,600 个位置。使用作者权重在 CPU 上逐路跑通了 BoolQ 1 题（2 个选项）以及 32K `niah_single_1` 1 题（输入 32,585 token、生成 128 token、无截断），均产生 JSON、CSV、XLSX。两个样本均得 0 分，仅用于检查端到端执行。目标 GPU 上的全套质量、速度和显存峰值仍待实测。

```bash
python -m pytest -q tests/test_native_hattention.py tests/test_hattention_reporting.py
```

- 在 Python 3.10.20、PyTorch 2.11.0 CPU、lm-eval 0.4.11、datasets 4.8.4、transformers 4.51.3 上，五项回归测试通过。使用作者完整权重、原配 tokenizer，经 `LLA_EVAL_DEVICE=cpu` 和 `eval.sh` 完成 BoolQ 单样本的两个选项打分。
- 使用完整 FP32 权重，流式前向与作者 `make_masked_H_matrix` 的逐层矩阵实现比较，8 个位置共 256,000 个 logits，最大绝对误差为 1.14e-5。此核对在 CPU 上执行。
- 六档任务名、窗口、分阶段任务清单与固定参照提交逐档核对。使用小尺寸随机模型跑通 lm-eval 的真实 1M RULER 生成和 PG19 评分，前向分别消费 1,048,065 和 1,048,577 个 token，并导出长度分数、PPL、bits/byte、资源汇总和 XLSX。另用可精确求和的递推输入核对全部 1,049,600 个位置。这些测试验证长窗口和指标管线。
- A800 上的整卡峰值、速度以及公开权重的全量质量分需要在目标环境实测。请保留双方的检查点、数据、长度、样本数和实际执行设置。
