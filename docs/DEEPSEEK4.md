# 36 层 V4-Flash 注意力基线

## 模型

以原始 Qwen3-8B-Base 的 LitGPT 格式权重和 tokenizer 为起点。保留 4096 维残差接口、独立 embedding 与 LM head、36 层的 dense SwiGLU 和块级 RMSNorm。36 个注意力模块重新初始化。在 10,929,049,984 个参数中，6,680,776,704 个继承自 Qwen，4,248,273,280 个重新初始化，全体参数参加 CPT。训练后保存完整 BF16 模型。

层布局取 V4-Flash 主干压缩率列表的前 36 项，即 `[0,0]+[4,128]*17`。每个注意力层使用 64 个 512 维查询头、一个 512 维共享 K=V、64 维部分 RoPE、1024 维查询低秩投影、8 组输出投影及可学习的 attention sink。局部窗口 128。CSA 的逐通道门控压缩重叠两个 4-token 块，独立的 64 头 × 128 维 indexer 读取历史并选择最多 512 项。HCA 压缩非重叠的 128-token 块并访问所有已完成的块。局部条目与压缩条目共享 softmax。压缩项的位置取块首，只有看到块末才可访问。[官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/2b2bebc1776b2cf88ca36f0b5b6f816ae0f5892f/config.json) · [官方注意力实现](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/2b2bebc1776b2cf88ca36f0b5b6f816ae0f5892f/inference/model.py)

实现使用 PyTorch。BF16 版本省去了官方量化模拟与配套的 Hadamard 变换。完全同分的 indexer 候选优先选较早的位置。纯滑窗层使用 theta 10000，压缩层使用 theta 160000，并将 YaRN 原始长度调整为 Qwen/niahLogKV 的 32768。Qwen 主体保留 dense MLP 和常规残差。发布结果时应注明迁移架构、精度、参数量和训练预算。

## 数据和训练

共享路径的默认值见 [8B 配置](../configs/deepseek4/qwen8b.yaml)。在仓库根运行。覆盖路径可设置 `DEEPSEEK4_BASE_CHECKPOINT_DIR`、`DEEPSEEK4_DATA_DIR`、`DEEPSEEK4_TOKENIZED_DIR` 和 `DEEPSEEK4_OUTPUT_DIR`。训练/评测作业可分别用 `DEEPSEEK4_PYTHON` 选择解释器。底模目录应含原始 `lit_model.pth`、`model_config.yaml` 和 tokenizer。小规模本地检查使用 `python -m deepseek4.evaluate --print-config`。

完整作业从每个节点运行同一条命令：

```bash
bash majob.sh all
```

`all` 先在每节点用 torch218 检查 CUDA BF16、NCCL、依赖、Base/tokenizer、训练语料和离线评测资产。它通过 lm-eval 加载原生主线任务，检查 RULER 的背景与问答文件、BABILong 的各长度/分组、LongBench v2 的各子集和 InfiniteBench 的文件与首条样本。主节点按 Qwen tokenizer 验证 PPL 文档可达到对应长度，复用参考评测器的文档选择缓存。检查成功后读取对照作业的分片并训练。所有训练进程等待 rank 0 写完权重及指纹，评测进程验证指纹后进入主线和六档评测。任何阶段失败都会以非零状态退出。单独运行 `bash majob.sh check` 可在目标环境执行相同的训练前检查。

8B 参考 YAML 直接读取 `LONG_PPL_DATA` 和 `LONG_PPL_BOOKS`。请保留对照作业导出的两项实际路径，并沿用同一份 `LONG_PPL_DOCS` 和 `LONG_PPL_CONCAT` 设置。单点 PPL 和书籍 PPL 在 512K/1M 档都需要能提供 1,048,576 tokens 的来源。完整模式若缺少这些变量或读不到足够长的文档，会在训练前报错。InfiniteBench 沿用显式目录、普通文件和 Hub 缓存的参考查找顺序。[8B 长档参考配置](https://github.com/HourunLi/LogKV/blob/a126a1b3a11262a5dea85c0416b57753a44e9c6f/exp/qwen8b-32k/eval_long_word_first.yaml)

1. 正式作业直接读取 8B LogKV 的 ProLong LitData 资产。按参照实现对 Qwen tokenizer 文件计算哈希，在 `DEEPSEEK4_DATA_DIR` 下定位 `litdata_<hash>_ctx32768`。`prepare` 核验索引和分片大小。两边使用同一底模、分片、LitData 版本、进程与 worker 数才能复现相同的输入顺序。每卡 16 个 worker，shuffle seed 42，块长 32,769，训练输入与目标相差一个 token。没有合成检索样本。
2. 全模型 CPT 使用 next-token CE，加 CSA 索引器从本层注意力质量计算的辅助交叉熵。没有外部 teacher。模型采用 BF16、FULL_SHARD、激活重计算，每个 micro-batch 同步分片梯度。词表交叉熵复用参考实现，按 1,024 个 token 分块。AdamW 的 betas 为 (0.9, 0.95)，eps 为 1e-8，weight decay 为 0.1，名称含 bias、norm 或 ln_ 的参数免衰减。前 100 次更新线性预热至 5e-6，之后按参考代码用已完成更新数计算余弦衰减，目标下限为 3e-6。沿用对照的无梯度裁剪设置。
3. 32,768 上下文 × 全局 batch 128 × 2,000 次优化器更新，共 8,388,608,000 个目标 token。8 卡、每卡 micro-batch 1 时累积 16 次。数据按相同配置最多遍历 10 个 epoch；如无法完成预算，作业报错。采用第 2,000 步权重作为正式评测点。[8B 对照配置](https://github.com/HourunLi/LogKV/blob/a126a1b3a11262a5dea85c0416b57753a44e9c6f/exp/qwen8b-32k/arc_gamma_k12_b128_p1024_2k.yaml) · [优化器与更新循环](https://github.com/HourunLi/LogKV/blob/a126a1b3a11262a5dea85c0416b57753a44e9c6f/demo.py)
4. 每 400 步，各 rank 在断点目录直接写入权重分片、AdamW 状态和 LitData 读取位置。所有 rank 写完后由 rank 0 创建完成标记；续训跳过缺少标记的新格式断点。配方相同且训练尚未结束时从最近完整断点续训。续训配方不匹配或最终导出不全时停止并保留现场。最终三个文件齐全时，`all` 直接校验权重并评测，`train` 直接返回。新训练使用新的 `DEEPSEEK4_OUTPUT_DIR`。每次启动训练会在 `attempt-*.json` 记录版本、设备和来源断点，单独变更 Git 提交不影响续训。默认输出为 `deepseek4/cpt-32k-b128-2k`。五个断点加最终 BF16 模型合计约 350 GB，使用独立共享存储。每次尝试保存独立的 `steps-from-*.jsonl`。最终 `training.json` 记录底模、分片索引指纹、依赖、实际步数、token 和 GPU 小时；GPU 小时包含之前尝试已记入日志的训练时间。评测前验证最终权重指纹。
5. 两种方法的输入和更新预算相同。CSA/HCA 模型的参数量、初始化、索引辅助损失和实际算力成本属于方法差异。历史 LogKV 作业实际完成的 token 和 GPU 小时需从该次作业日志核对。64K–1M 的五个档位属于训练长度外推。

多节点需要共享资产和输出目录，使用 `MA_NUM_HOSTS`、`VC_TASK_INDEX`、`MASTER_ADDR`、`MASTER_PORT` 与 `MA_NUM_GPUS`。也支持 `NNODES`、`NODE_RANK` 与 `NPROC_PER_NODE`。一体化入口使用独立的 torchrun 进程依次启动各阶段，ModelArts 环境可由作业名、任务名及主节点索引推导主机地址。单节点使用 standalone，多节点各阶段使用不同 rendezvous 端口。评测使用现有 torch218 环境，检查 lm-eval 0.4.11 和 datasets 4.8.4。

## 评测

### Ulysses 预算对照

[评测命令](../README.md#复用-deepseek4-cpt-权重评测)从现有 DeepSeek4 CPT 导出读取权重。默认目录为 `/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/deepseek4/cpt-32k-b128-2k`，可通过 `DEEPSEEK4_OUTPUT_DIR` 或 `--checkpoint` 覆盖。缺少最终导出或指纹不符时停止。训练分片不能替代最终权重。

- `--ulysses long` 默认跑六档共 12 个阶段，每档包括 RULER、BABILong QA1–5、LongBench v2、多轮 NIAH、单点 PPL、Books PPL 的各个曲线点。InfiniteBench 到 256K，RULER SQuAD 到 128K。每任务上限按配置为 100 条。32K 关闭 RoPE 缩放，后续各档的 YaRN 因子依次为 2、4、8、16、32。
- 追加 `--lengths 32k,256k,1m` 可从上述计划中选择三档，保留每档的完整任务和预算校验。Ulysses 模式忽略环境变量 `EVAL_LENGTHS`，只接受显式的长度参数。默认按所选长度创建子目录，指定 `--output` 时沿用原有输出规则。
- `--ulysses main` 单独跑原生 32K 的 49 个 main 入口及 20 个 NIAH 入口，NIAH 使用 1K、2K、4K、8K、16K 和 32K，默认不限制样本。两组评测互不去重，所有选中任务都必跑。
- 两组命令的总 PPL 默认读取 `$HF_HOME/long_ppl_data/emozilla--pg19-test`，Books 各档共用 `$HF_HOME/long_ppl_books_1m/emozilla--pg19`。可用 `LONG_PPL_DATA` 和 `LONG_PPL_BOOKS` 覆盖。512K/1M 优先采用对应的 `_1M` 环境变量。离线环境需准备 `$HF_HOME/nltk_data/tokenizers/punkt_tab/english/`。
- 每阶段的 `protocol.json` 记录任务、数据、训练来源和预计缓存。评测前按底层 storage 去重统计实际分配，若与计划不符或超出 Ulysses 上限则停止。结果 JSON 的 `cache_budget` 包含 `target_cache_bytes`、`persistent_cache_bytes`、`unused_reference_bytes`，以及参考和实际的 `reference_kv_byte_compression_factor`、`kv_byte_compression_factor`。

### 推理加速

各档评测默认每次预填充 2048 个 token，保留 `DEEPSEEK4_PREFILL_CHUNK` 覆盖方式。每层的 Q 和分组 O 投影按整块运行。相同 theta 和 YaRN 参数的层共享按需计算的 RoPE 表，重置后按位置复用。只计算生成或评分所需的词表输出。

- 在 A800（SM80）上使用本项目的 Triton BF16 内核。每个查询从滑窗和共享压缩池直接读取 K=V。CSA 按选中索引读取，HCA 顺序读取已闭合的块。在线 Softmax 合并两者和每头的 sink。单 token 解码将历史分成最多 32 份，按各段的最大值、归一化分母和加权和合并，sink 仅计一次。整个过程无需复制完整压缩池或按查询展开历史 KV，临时分段归约空间不进入常驻缓存。
- A800 首次设置缓存时独立验证注意力和 CSA 打分。注意力自检包含滑窗、CSA、HCA 和单步解码，逐查询逐头对照 FP32 参考，要求相对 L2 误差不超过 3%。成功时 `prefill` 和 `decode_attention` 都为 `triton_sm80`，`index_score` 为 `triton-<版本>`。无需 FlashMLA。可在仓库根目录用评测解释器执行 `python -m pytest -q -rs tests/deepseek4/test_index_score.py tests/deepseek4/test_sparse_attention.py` 做独立数值对照，不加载 CPT。

- 在 SM90 上自动检测环境中的 [DeepSeek 官方 FlashMLA 的 Hopper 兼容版](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7)。按[该版稀疏预填充接口](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/flash_mla/flash_mla_interface.py#L171-L204)用 BF16 小样例验证 attention sink 与无效索引。通过后，单请求多 token 预填充使用 `flash_mla_sparse_fwd`。滑窗、已闭合的压缩块和 sink 共享归一化，索引用 −1 补齐到 128 的倍数。单 token 解码继续用原生 BF16 注意力，不量化 KV。
- CSA 在预填充和解码时都检查全部可见候选。SM80、SM90 上通过自检的 Triton 内核融合点积、ReLU 和带符号的逐头加权归约，保留两次 BF16 舍入。分块选出全局前 512 项，同分优先较早块。HCA 仍读取全部已闭合的块。
- 两项加速独立启用。缺包或兼容性自检未通过时明确告警，受影响的运算走 BF16 PyTorch。PyTorch 按 8192 个历史项分块打分，注意力按 CSA 64、HCA 16 个查询分块。正常前向中的错误及显存不足直接报错。作业不会下载或安装软件。

启动日志 `V4 inference` 和结果 JSON 的 `inference_metrics.backends`、`prefill_chunk_size` 记录实际路径和块大小，`protocol.json` 记录可用的包版本。临时拼接的共享 KV、索引和投影计入峰值显存，常驻缓存统计仍排除共享 RoPE 和临时工作区。融合内核的归约顺序可能造成舍入差异，临界分数的排序及生成结果可能随之变化。目标卡吞吐和完整任务指标需在 ModelArts 实测。

### 原始 niahLogKV 流程

`bash majob.sh eval` 加载训练清单指定的模型，按顺序运行 49 个 main 入口、20 个 NIAH 入口及六个长度的去重任务。源协议为 [niahLogKV@a126a1b](https://github.com/HourunLi/LogKV/tree/a126a1b3a11262a5dea85c0416b57753a44e9c6f)。支持 RULER、BABILong、LongBench v2、多轮 NIAH、单点 PPL、书籍 PPL 曲线以及至 256K 的 InfiniteBench。RULER SQuAD 至 128K。多轮 NIAH 在同一次会话共享缓存。各长档窗口为目标长度 + 1024，默认逐档 YaRN 和每任务最多 100 条。完整运行和单选超长档的默认套件与参考入口一致。单独使用 `eval` 时保留参考入口的可选任务规则。一体化入口调用 `eval --full`，此时所有受支持的套件均必跑。

```bash
bash majob.sh eval --print-config
bash majob.sh eval --checkpoint /path/to/trained --output /path/to/new-eval
bash majob.sh eval --no-main --lengths 512k,1m --suites ruler,turns,ppl,books,babilong,longbench2
```

可用 `HF_HOME`、`BABILONG_DIR`、`LONGBENCH2_DIR`、`LONG_PPL_DATA`、`LONG_PPL_BOOKS`、`LONG_PPL_DOCS`、`INFINITEBENCH_DIR` 指定与参照相同的离线数据。每阶段保留 `protocol.json` 及参考评测结果文件，包含实际任务、环境、权重、样本和推理指标。重新运行时用新的输出路径。Qwen 的原生上下文是 32K，六档评测使用同一训练产物。

### 评测的 CPU 内存

`--ulysses` 选择对照预算和评测计划。推理按请求做数据并行，每个请求的完整序列由一个 rank 运行原生 CSA/HCA。训练仍使用 FSDP。

多卡评测由全局 rank 0 运行一次 lm-eval，保留任务、完整输入和逐样本评分。其他 rank 通过 Gloo 分批接收各自的请求，省去评分文档，处理后释放提示。仍按 `rank::world_size` 分配，答案按原序归并，KV 和速度记录只汇总到 rank 0。默认使用 lm-eval 的单进程 bootstrap，保留抽样次数和种子。JSON 写出失败会中止作业。

评测用 mmap 读取最终权重。各 rank 的 `[mem]` 记录加载前后、`generate_until` 开始、汇总前后和评分后的 RSS、峰值及 cgroup 用量与上限。rank 0 另记生成进度和写出前后用量。共享映射的页可能计入多个 rank 的 RSS，分析节点内存以作业 cgroup 的统计范围为准。rank 0 仍需容纳当前阶段的全部任务和样本，目标节点峰值待实测。

## 缓存和验证

ModelArts 无法通过缓存别名读取 SocialIQA 时，预检和正式评测会尝试直接读取 niahLogKV 确认过的本地 Arrow 快照。可用 `SOCIAL_IQA_CACHE_DIR` 指定同一份数据的完整快照目录，其中须包含 `dataset_info.json` 和各 split 的 Arrow 文件。日志中的 `explicit_cache_loaded` 报告实际路径和样本数，`explicit_cache_failure` 标明访问失败的路径。

按一个共享 KV 头的逻辑存储位置计数。每层有最近的最多 128 个位置，每个 CSA 层再存 floor(T/4) 项、每个 HCA 层再存 floor(T/128) 项。逐次统计检查实际缓存游标与已回填 token 数一致，汇总使用总 dense 槽位除以总有效槽位。常驻字节另计 index key、局部 KV、压缩池和用于跨块压缩的尾部 hidden 状态。与 Qwen BF16 dense 字节比较时使用其原生 8 个 KV 头与独立 K/V。GPU 峰值包含权重、激活和临时工作区，由正式运行单列。

[Ulysses K48 Hybrid 配置](https://github.com/HourunLi/LogKV/blob/4f39a5c16d5e81e4df080180648c3269fc59f2b2/exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k48_p1024_hybrid.yaml)使用 K12 CPT checkpoint、P1024、B′=182。字节上限取该版本实际注册缓存的去重分配字节，排除共享 RoPE。V4 仍使用自己的 CPT 权重，保持原有压缩池和滑窗大小。CSA 的 top-k 控制读取数量，完整压缩池和索引都计入常驻存储。

下表按 batch 1 统计，已用 36 层的 CPU BF16 缓冲区核对。两个字节压缩比的分子均为同窗口 Qwen3-8B BF16 Full KV 的字节数，即 `窗口 × 36 × 4096`。长评窗口多留 1024 个生成位置。原生主评测使用 32768 个位置。

| 长度 | Ulysses 上限（B） | V4 常驻（B） | Ulysses 字节压缩比 | V4 字节压缩比 |
|---|---:|---:|---:|---:|
| 原生 main | 3,244,618,368 | 206,372,864 | 1.49× | 23.413× |
| 32K | 3,244,618,368 | 212,082,688 | 1.54× | 23.495× |
| 64K | 3,991,888,512 | 394,797,056 | 2.46× | 24.860× |
| 128K | 4,739,158,656 | 760,225,792 | 4.11× | 25.622× |
| 256K | 5,486,428,800 | 1,491,083,264 | 7.07× | 26.025× |
| 512K | 6,233,698,944 | 2,952,798,208 | 12.43× | 26.233× |
| 1M | 6,233,698,944 | 5,876,228,096 | 24.83× | 26.338× |

`python -m deepseek4.budget` 可复算长评的逻辑槽位倍数、实际字节和上限。

本地验证覆盖 36 层 meta 模型精确参数量、小模型因果性、整段/分块/单 token 等价、重置、indexer 和压缩器梯度、真实 LitGPT 加载与无教师全模型 CPT、训练权重回读和参考评测器请求路径，以及六档任务计划。另在 torch 2.11.0 的 CPU/Gloo 双进程小模型上完成FSDP 梯度累积、断点恢复后与连续训练逐参数一致、逐层 BF16 权重导出及严格回读。开发机运行 Python 3.11；平台记录为 Python 3.10.20、torch 2.11.0+cu128，两侧的 pyarrow 与 jsonargparse 小环境版本也不同。开发机测试环境缺少 LongBench v1 的 fuzzywuzzy 与 rouge，目标环境将使用自己的包在训练前检查。未在目标 CUDA 平台训练 8B 主体或执行 32K–1M 真实任务。

评测快照的来源、许可证、包名和模型接入修改记录见 [SOURCE.json](../deepseek4/_vendor/niahlogkv/SOURCE.json)。数据准备与文件指纹代码复用本仓库 `9af3958` 的 Hybrid CSA，遵循根目录 Apache-2.0 许可证，迁入私有命名空间，并对不完整的预处理目录报错。
