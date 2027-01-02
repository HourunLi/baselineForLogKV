# H2O baseline

## Query-agnostic 长评 · Qwen3-8B-Base · Ulysses P3/A6

在 ModelArts 的 torch218 环境中，每节点在当前分支根目录运行一次。

```bash
bash majob.sh configs/h2o_8b.yaml
```

使用原始 Qwen3-8B-Base 与配套 tokenizer，免训练。加 `--print-config` 可核对权重、任务、各层容量和预算。结果在 `outputs/H2O/query_agnostic/base/`。默认每个任务最多 100 条，缺数据或识别不到问题边界时停止。

默认结果文件名带时间戳。设置 `EVAL_OVERWRITE=1` 后，每个阶段直接覆盖该目录下的 `eval_results.json` 和配套的 CSV、XLSX 文件。若本轮没有压缩记录或 XLSX 写入失败，会移除对应的旧文件。

只跑 32K、64K、128K、256K、512K、1M 的长评。每档的 `long*/main` 包含 BABILong、长文 PPL、Books 各曲线点、四轮 NIAH、LongBench v2 和支持到 256K 的 InfiniteBench。`long*/niah` 跑 RULER，SQuAD 至 128K，后续各档 12 项。共 12 个阶段，独立 main 主评测关闭。

### 长评的主机内存

在 torch218 的 lm-eval 0.4.11 中，rank 0 按小批构造请求，评分与输出按需从原数据读取文档。零样本任务不再提前复制示例集，BABILong 的两个固定示例保留。完整样本、输入哈希、指标和两份 JSON 都保留。只对核验过的 Qwen3 tokenizer 在独立单词边界分段，其他词表或无安全分界的文本沿用整段编码。

512K/1M RULER 冷缓存逐条写入，已有缓存可复用。PPL、Books 和手工 JSON 版 BABILong 使用本地临时 Arrow 文件，InfiniteBench 的渲染文本按需暂存。请为节点临时目录留出磁盘空间，内存文件系统会占用主机内存。原始数据与共享缓存无需清理。

日志中的 `[host-memory]` 会列出进程当前与历史峰值 RSS、容器当前与峰值字节及内存事件。容器峰值包含其他进程及可回收的文件页，跨阶段可能累积。若发生超时，结合缺席 rank 的日志与 OOM 事件定位。

### 长评加速

多卡评测由 rank 0 在发送并释放远端分片后，预取一批请求，与当前批推理重叠。原始分片、样本顺序及随机流保持不变。长文档按原来的 2,048 token 分块处理，无需 logits 的块仍更新最后一层缓存，跳过该层不用的输出投影和 MLP。

CUDA 上按原 topk 顺序直接写入保留槽位，近期窗口用连续拷贝，复用旧 K 存储写入 V。无输出末层仍计算全部注意力质量，保留原 FP32 累加顺序，只跳过概率与 V 的乘积。

### 缓存与评分

沿用本分支 H2O 的累计注意力质量与近期窗口各半的保留规则。FP32 累计分数计入常驻开销。2,048 个预填写入槽与后缀共用，按两者较大值计费。

保留原模板、整段分词、原截断规则、YaRN、生成停止和计分方式。控制变量是截断后实际送入的文档 token。跨界 token 归入问题。以最多 2,048 个 token 一块流式处理文档，之后冻结文档 KV。问题、选项提示、生成历史及 PPL 续文只追加，无法改变文档选择。四轮问题共享同一份缓存。原始文档相同但问题长度不同时，基准的截断仍可能产生不同的文档 token，应对照 `document_sha256`。

Math.Find 同时含前置和后置问题。先独立缓存列表，再隔离编码前置问题，两段互不可见。RoPE 原点平移到列表开头，保留相对距离。最后的问题能读取两段缓存。该子任务的注意力可见性有变化，结果中 `isolated_question_prefix=true`，比较时应对齐此处理。

`kv_compression.samples` 保存原输入哈希、实际文档哈希、边界类型、问题长度、是否读到压缩历史、逻辑保留槽及常驻字节。`cache_budget` 中常驻分配包含 BF16 K/V、预留空间及方法特有的常驻张量，共享 RoPE 和临时工作区另计。RULER 预留 1,024 个交互位置，其他长评预留 4,352 个以容纳 4,096 token 的 PPL 续文。各阶段在读取样本前固定预算。实际显存峰值看 `inference_metrics`。

| 长度 | P3 字节上限 | 长评非 RULER 分配字节 | RULER 分配字节 | 目标压缩率 |
|---|---:|---:|---:|---:|
| 32K | 3,233,008,512 | 3,233,006,208 | 3,232,985,472 | 1.54× |
| 64K | 3,984,425,856 | 3,984,368,256 | 3,984,347,520 | 2.46× |
| 128K | 4,731,709,824 | 4,731,569,280 | 4,731,697,152 | 4.12× |
| 256K | 5,474,874,240 | 5,474,757,888 | 5,474,737,152 | 7.09× |
| 512K | 6,222,144,384 | 6,222,107,520 | 6,222,086,784 | 12.45× |
| 1M | 6,222,144,384 | 6,222,107,520 | 6,222,086,784 | 24.87× |

上表按 [Ulysses P3](https://github.com/HourunLi/LogKV/blob/37df00c50e0e1e0a1cf651f889c20cdbd7e11210/exp/qwen8b-32k/eval_ulysses_p3_full.yaml) 的真实常驻张量和包含 1,024 个生成位置的窗口计算，启动时核验分配。评测实现来自 [baselineForLogKV 的 8B 评测器](https://github.com/HourunLi/baselineForLogKV/tree/3b103948d12db1f28aa2e5d5e0fac5c681d34249)，来源和改动见 [SOURCE.json](kvbench/_vendor/niahlogkv/SOURCE.json)，随附 [Apache-2.0 许可证](kvbench/_vendor/niahlogkv/LICENSE.md)。可用 `python -m tests.smoke_query_agnostic` 跑小模型合成样本。

---

以下保留旧入口及对应预算，复现上述协议时请使用本页第一条命令。

## Qwen3-8B-Base，32K–1M 长评

在 ModelArts 每个节点执行一次。使用原始 Base 权重，免训练。预算对齐 [LogKV Ulysses K48 Hybrid，P1024，B′=182](https://github.com/HourunLi/LogKV/blob/4f39a5c16d5e81e4df080180648c3269fc59f2b2/exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k48_p1024_hybrid.yaml)。该参照使用 K12 CPT 权重，比较时需区分权重差异。

```bash
bash majob.sh configs/niah/qwen8b.yaml
```

每档先跑 BABILong、LongBench v2、多轮 NIAH、总 PPL、Books PPL 全部曲线点和支持的 InfiniteBench，再跑 RULER。每个任务最多 100 条，缺数据报错。InfiniteBench 到 256K，RULER SQuAD 到 128K。总 PPL 默认读 `$HF_HOME/long_ppl_data/emozilla--pg19-test`，六档 Books 共用 `$HF_HOME/long_ppl_books_1m/emozilla--pg19`。

只跑原生主评测和对应的 NIAH 阶段时使用

```bash
bash majob.sh configs/niah/qwen8b.yaml --main --lengths none
```

| 长度 | 含生成预留的窗口 | Ulysses 上限（B） | H2O 每层每组保留数 | H2O 常驻字节（B） | 字节压缩比 |
|---|---:|---:|---:|---:|---:|
| 32K | 33,792 | 3,244,618,368 | 19,801 | 3,244,576,896 | 1.54× |
| 64K | 66,560 | 3,991,888,512 | 24,829 | 3,991,777,920 | 2.46× |
| 128K | 132,096 | 4,739,158,656 | 29,858 | 4,739,127,552 | 4.11× |
| 256K | 263,168 | 5,486,428,800 | 34,886 | 5,486,328,576 | 7.07× |
| 512K | 525,312 | 6,233,698,944 | 39,915 | 6,233,678,208 | 12.43× |
| 1M | 1,049,600 | 6,233,698,944 | 39,915 | 6,233,678,208 | 24.83× |

压缩比取同窗口 BF16 Full KV 字节除以常驻缓存字节。H2O 每层每组先预留 2,048 个 BF16 K/V 位置，再按每条 512 B K/V 和 4 B 累计分数向下取整。最近窗口占一半，奇数时多出的一条给 heavy hitters。共享 RoPE 和临时工作区不计入，CUDA 峰值单独记录。

结果在 `outputs/niahlogkv/8b/baseline/h2o/ulysses-k48-p1024-hybrid/long<长度>/{main,niah}/`。核对 JSON 的 `cache_budget` 中 `reference_logkv_bytes`、`persistent_cache_bytes`、`unused_reference_bytes` 和 `kv_byte_compression_factor`。加 `--print-config` 可预览 12 个阶段。显式传 `--logkv-budget-k 12`、`24` 或 `48` 仍选择旧版 v2 预算，单窗口可用 `--logkv-budget-result` 指定 LogKV 结果 JSON。

### 8B 多卡运行与核对

- rank 0 构建一次 lm-eval 任务并分词，按有效长度分批分发。采样请求保留原 rank 和顺序。响应、逐请求 KV 和耗时按原索引还原。日志 `[host-memory]` 每个 rank 默认每 300 秒显示任务、进度、RSS 和可用的 cgroup 内存事件。同步超时仍为 7200 秒。
- PPL 逐篇读取已有 JSON 选文或原始数据。各阶段复用本次启动的临时 uint32 文件，正常退出自动清理，共享选文只读。六档各选满 100 篇时建议给 rank 0 所在节点的临时目录留出约 1.1 GiB 用于选文。空间不足会告警并逐篇直读。
- A800 上启动时自动校验 Triton 融合评分。查看 `H2O scoring by rank` 或结果 JSON 的 `inference_metrics.h2o_scoring_by_rank`。`triton_sm80` 使用融合缩放、掩码、Softmax 和列求和，`torch_grouped` 使用分组 PyTorch。缺少 Triton 或自测失败会告警，显存不足直接报错。两条路径都对所有查询按 256 行分片累计 FP32 分数，不改变 2048 个 token 一块的淘汰时机、最近窗口或 Top-K 规则。浮点归约顺序不同可能影响极接近的候选分数。
- 同一任务中连续、上下文相同且选项各为单 token 的请求可共用一次因果前向。每项独立取分并保留逻辑 KV 统计，首项记录本次前向时间和 token 数，复用项的 `forwarded_tokens` 和耗时为零。汇总的 `scoring.input_tokens` 只统计实际前向，`shared_choice_reuses` 为省去的重复前向次数。

## Qwen3-1.7B-Base 旧版评测

以下为旧版 1.7B 实验。本分支是一个**独立项目**：在 Qwen3 上实现 H2O（Heavy-Hitter Oracle），并按 SemanticLogKV 的数据集、请求接口和指标口径评测，用于横向对比。

- H2O 的 prompt 压缩规则移植自 [KVCache-Factory](https://github.com/Zefan-Cai/KVCache-Factory)（MIT），见 [LICENSE](LICENSE)；可选的 decode 期淘汰按 [H2O 原实现](https://github.com/FMInference/H2O) 的 real-drop 策略自行实现。
- 评测侧的模型、tokenizer、KV cache、生成、打分、指标和结果格式全部在本仓库实现。**不 import、不加载 litgpt / SemanticLogKV 的任何代码**，只依赖 PyTorch、tokenizers、lm-eval 等通用库。
- 与 SemanticLogKV 对齐的内容是“行为”：同一份原始 Base 权重、同一 tokenizer 规则、同一 lm-eval 任务与缓存、同样的截断/生成/打分规则、同样的 KV 槽位与速度指标定义、同样的结果文件布局。
- 统一实现规则见 [AGENTS.md](AGENTS.md) 与 [Baseline 实现规范](docs/BASELINE_IMPLEMENTATION_GUIDE.md)，评测环境、路径、依赖写法与已知坑见 [Baseline 环境与避坑清单](docs/BASELINE_ENVIRONMENT.md)。正式评测为 32K 窗口，完整任务为项目内 [configs/eval_suites.yaml](configs/eval_suites.yaml) 维护的 47 个 main 入口和 3 个 NIAH（仅 `[32768]`），由 `majob.sh` 分两阶段运行；另有 64K / 128K 长文本评测，H2O 在其中流式运行、与 SemanticLogKV 同内存，见[下文](#64k--128k-长文本流式同内存)。

## KVCache-Factory 是怎么比较不同方法的

KVCache-Factory 把多种 KV 压缩方法放在同一个推理入口下，用参数切换：

| 组件 | 作用 |
|---|---|
| `pyramidkv/monkeypatch.py` 的 `replace_llama(method)` / `replace_mistral(method)` | 按 `--method` 把 HF `LlamaAttention.forward` 等替换成对应方法（`h2o`、`pyramidkv`、`snapkv`、`streamingllm`、`fullkv` 等） |
| `pyramidkv/pyramidkv_utils.py` 的 `*KVCluster.update_kv` | 每种方法的核心：prefill 时用完整 KV 计算注意力，然后只把选中的 KV 写进 cache；decode 时在压缩后的 cache 上追加 |
| `run_longbench.py` / `run_needle_in_haystack.py` / `run_ruler.py` | 三个评测 runner；`--max_capacity_prompts` 设定每层预算，`--kv_cache_granularity`、`--gqa_score_agg` 控制 GQA 布局 |
| `scripts/scripts_*/eval.sh`、`eval_methods.sh`、`metrics.sh` | 单次运行、预算扫描（64…4096）与打分汇总 |

例如 `python run_longbench.py --method h2o --model_path ... --max_capacity_prompts 128 --attn_implementation flash_attention_2`；换成 `--method pyramidkv` 即比较 PyramidKV。

不能直接拿它和 SemanticLogKV 比：它只 patch Llama/Mistral（锁定 transformers 4.44.2，没有 Qwen3 的 q/k norm），其 RULER/LongBench 数据、prompt 模板、HF `generate` 停止规则和打分都与 SemanticLogKV 不同；它的 H2O 一次性构造 L×L 注意力矩阵，32K prompt 需要几十 GB。因此本分支只移植 H2O 的算法核心，再按 SemanticLogKV 的接口自己实现评测。

## 方法实现

每层的流程：

1. **Prefill**：用整段 prompt 的完整 K/V 做因果注意力（prefill 输出不受压缩影响）。
2. **累计注意力评分**：每个旧 key 的分数 = 所有 prompt query 对它的注意力概率之和（因果 softmax），GQA 下按组聚合。按 query 分块计算，不生成完整 L×L 矩阵；累加用 fp32。
3. **淘汰**：保留分数最高的 `max_capacity_prompt - window_size` 个旧 token（heavy hitters）和最后 `window_size` 个 token，其余 K/V 不再存储。prompt 短于预算时不压缩。各层预算相同。
4. **Decode / 续写**：默认（KVCache-Factory 语义）新 token 直接追加，不再淘汰。
5. **`--decode-evict`（H2O 原论文语义）**：cache 保留每个条目的累计分数；之后每次前向显式计算注意力，把新的注意力概率累加到分数上，超出预算时淘汰最近窗口以外分数最低的条目，cache 始终保持 `max_capacity_prompt`。

| 参数 | 默认值 | 来源/说明 |
|---|---|---|
| `max_capacity_prompt` | 2048 | KVCache-Factory 初始化默认 |
| `window_size` | 8 | KVCache-Factory runner 对 `h2o` 的设置；H2O 原论文通常 heavy 与 recent 各占一半，可设为预算的一半 |
| `decode_evict` | false | true 时 decode 期持续淘汰（原 H2O） |
| `score_chunk_size` | 512 | 评分分块大小，只影响显存和速度，结果相同 |
| `kv_cache_granularity` | `kv_head` | 每个 KV head 一份条目，与 SemanticLogKV 的 KV group 槽位同单位；`query_head` 复现旧布局（GQA 下条目翻倍） |
| `gqa_score_agg` | `mean` | 组内 query head 分数聚合 |

分块评分在测试中与完整注意力矩阵逐元素比较；保留结果与 KVCache-Factory 原始 `H2OKVCluster` 代码逐元素一致。Qwen3 模型本身与 Transformers 的 `Qwen3ForCausalLM` 做了数值对照。

**选择题/PPL 打分**（`--loglikelihood-mode`）：H2O 只在一次前向结束后压缩，同一次前向内的 token 看到的都是完整 KV。默认 `compress_context` 先 prefill 并压缩 context，再在压缩后的 cache 上为 continuation 打分（与生成答案时的处境一致）；`single_forward` 一次前向打完分，结果等同 FullKV。rolling PPL 的 context 只有 1 个 token，不会触发压缩。NIAH 是生成任务，不受此选项影响。

## 与 SemanticLogKV 的对齐

| 项目 | 本分支做法 |
|---|---|
| 权重 | 直接读取 SemanticLogKV 实验 `ckpt_dir` 下的原始 `lit_model.pth`（参数名按 LitGPT 布局，无需转换），也支持 HF safetensors；严格加载，缺/多张量即报错 |
| tokenizer | 自行实现与参考评测相同的规则：BOS/EOS 来自 `tokenizer_config.json` 与 `generation_config.json`，自动去除后端多加的 BOS/EOS，不加 chat template |
| 任务与数据 | 评测环境中的 lm-eval（torch218 为 0.4.11；任务定义随版本变化，见“环境”一节）；`--suite main` 为参照版本 `eval.sh` / `majob.sh` 的 47 个 main 入口（14 通用、20 LongBench、13 LongBench-E，任务组由 lm-eval 展开），不传 NIAH metadata；`--suite niah` 为 `niah_single_1/2/3`，`metadata.max_seq_lengths=[32768]`，`metadata.pretrained` 原样使用 Base 路径字符串；HF/RULER 离线缓存根目录相同，评测强制离线，不提供联网下载开关 |
| 截断 | 打分时左截断 context；生成时先预留 `max_gen_toks` 再左截断 prompt；空 context 用 `[bos]` |
| 生成 | 非采样时 temperature/top_p 置 0 走 argmax；只在 EOS 或长度上限停止，不执行 `until` 字符串（与参考评测一致） |
| 打分 | continuation `bos=False` 单独编码；fp32 log-softmax，1024 位置分块；rolling 窗口 `max_seq_length-1` |
| KV 指标 | 请求结束、释放 cache 前快照；分母为已前向 token × 层 × KV group，不含最后一个未回填的输出 token；汇总用 ΣS/ΣD；`recent`=最近窗口（含追加 token），`exact`=保留的 heavy hitters，`hierarchical`=0 |
| 速度/显存 | 同样的 prefill（含首 token 采样，H2O 评分与淘汰计入 prefill）/decode 计时边界与每请求 CUDA 峰值 |
| 多卡 | 每卡一份模型，按 `requests[rank::world]` 分配，Gloo 汇总后按原顺序重排 |
| 预处理缓存 | 原始离线 `load_dataset` 缓存照常读取；map/filter 结果用 `datasets.disable_caching()` 写进程私有临时文件，多 rank 不竞争共享挂载上的同一缓存文件 |
| 输出 | `eval_results_<run_id>.json`（`cache_budget`、`kv_compression`、`inference_metrics`、`metadata`、`results`，含 lm-eval 逐样本日志）及 `.kv_compression.csv`、`.inference_metrics.xlsx`、`.csv`、`resolved_eval_<run_id>.yaml`；`run_id` 为启动时间，同目录已存在时自动加后缀，不覆盖历史结果 |

`cache_budget.persistent_cache_bytes` 为 `null`：cache 按需增长，没有 SemanticLogKV 那样的预分配常驻缓冲；逐请求的 `retained_kv_bytes` 给出保留条目的 K/V 字节数（不含预留空位与临时打分工作区）。

## 环境

评测在 SemanticLogKV 的评测环境 torch218 中进行，**不安装本项目，也不往其中安装任何包**（包括 `[eval]` extra 和 `pip install -e .`）。
入口脚本先 `cd` 到项目根目录再用 `python -m` 启动，torchrun 的各个进程也从这里 import `h2okv`，所以只需要把代码放到服务器上：

```bash
# 首次检出：仓库的默认分支是 DMS，必须用 -b 指定本分支；已有目录不能靠 git pull 换分支
git clone -b H2O https://github.com/HourunLi/baselineForLogKV.git /data/lihourun/baselineForLogKV/H2O
source /home/ma-user/anaconda3/bin/activate torch218
cd /data/lihourun/baselineForLogKV/H2O
git branch --show-current    # 应为 H2O；目录里应有 h2okv/，不应有 dms/ 或其他方法的包
```

2026-10-16 的 torch218 为 torch 2.11.0+cu128、lm-eval 0.4.11、datasets 4.8.4、transformers 4.51.3、tokenizers 0.21.4、pyarrow 23.0.1，
完整清单见 [docs/BASELINE_ENVIRONMENT.md](docs/BASELINE_ENVIRONMENT.md) 第 1 节。代码适配这个环境：

- 评测入口在 import 评测框架之前只检查代码和共享缓存的最低要求：`lm-eval>=0.4.9`（本项目用到的 `LM` 请求接口、`simple_evaluate`、`TaskManager` 与 `make_table`）、`datasets>=4.7`（共享缓存中 IFEval 条目的 `Json` 特征类型从 4.7 起可读）。不满足时报错，提示回到 torch218 评测，而不是改动环境。
- 精确版本写进每个结果的 `provenance.versions`（torch、transformers、datasets、pyarrow、lm-eval、tokenizers、numpy），另有解释器、CUDA 运行时与驱动、各 rank 的主机与 GPU。`compare_results` 要求双方这六个包的版本一致。
- `pyproject.toml` 只写代码真正 import 的包的下限，torch218 全部满足，也不排除其中任何版本。`[eval]`（`lm-eval[ruler,longbench,ifeval]>=0.4.9`、`datasets>=4.7`、`pandas>=1.5`、`xlsxwriter>=3`）只用于另建环境；transformers 随 lm-eval 而来，不单独声明。prefill 使用 PyTorch SDPA，不需要 FlashAttention、accelerate、sentencepiece 或 openpyxl。
- 若曾按旧说明在 torch218 中执行过 `pip install -e .`，可用 `python -m pip uninstall semanticlogkv-h2o-baseline` 撤销本项目的 editable 条目。若还装过旧的 `[eval]`（它会把 lm-eval 降到 0.4.9、datasets 降到 3.x），按 [docs/BASELINE_ENVIRONMENT.md](docs/BASELINE_ENVIRONMENT.md) 第 1 节导出环境快照，与其中的版本表核对；有差异时交由环境维护者恢复，不在共享环境里自行重装。

**lm-eval 版本决定任务定义。** 0.4.9 与 0.4.11 的 LongBench / LongBench-E 数据源（`THUDM/LongBench` → `Xnhyacinth/LongBench`）、
prompt 字段（`{{input}}` → `{{question}}`）和解码方式（`do_sample: True` → `False`）都不同；本项目生成时 `do_sample` 为假即 argmax，
所以 0.4.11 下 LongBench 是贪心解码。arc、ceval、ifeval 与 RULER（NIAH）任务文件两版无差异。只比较同一 lm-eval 版本下的结果；
SemanticLogKV 来自其他版本的旧结果须在 torch218 中重跑。详见 [docs/BASELINE_ENVIRONMENT.md](docs/BASELINE_ENVIRONMENT.md) 第 5 节。

## 运行方式

以下命令都在仓库根目录执行。

每次运行必须二选一：`--suite main|niah|longbench`（项目内任务清单，输出写入 `<output>/<suite>/`）或 `--tasks`（诊断用的显式任务列表）。

```bash
# 0) 只解析配置，不加载权重和数据
python -m h2okv.evaluate --config configs/qwen3_1.7b_32k_h2o.yaml --suite main --print-config
python -m h2okv.evaluate --config configs/qwen3_1.7b_32k_h2o.yaml --suite niah --print-config

# 1) 每个任务 4 条样本的冒烟检查（单卡）
bash scripts/evaluate.sh configs/qwen3_1.7b_32k_h2o.yaml --suite niah --limit 4
bash scripts/evaluate.sh configs/qwen3_1.7b_32k_h2o.yaml --suite main --limit 4

# 2) H2O 原论文语义：decode 期持续淘汰，heavy/recent 各占一半
bash scripts/evaluate.sh configs/qwen3_1.7b_32k_h2o.yaml --suite niah --limit 4 --decode-evict --window-size 1024

# 3) 同一流程的 FullKV 对照（不删 KV，检查流水线本身）
bash scripts/evaluate.sh configs/qwen3_1.7b_32k_h2o.yaml --suite niah --method fullkv --limit 4

# 4) 预算扫描（可选，不属于默认流程），结果分别写到 outputs/h2o-b<预算>/<suite>/
BUDGETS="128 512 2048" bash scripts/sweep_budget.sh configs/qwen3_1.7b_32k_h2o.yaml --suite niah --limit 50
```

常用覆盖项：`--max-capacity-prompt`、`--window-size`、`--decode-evict`、`--score-chunk-size`（显存紧张时调小）、`--kv-cache-granularity`、`--limit`、`--output`、`--model`（SemanticLogKV 的 `ckpt_dir` 或 HF 目录）、`--hf-cache-base`（已准备好的离线缓存根目录）。评测从不联网下载数据；缺数据时直接报错。共享离线缓存只读：报 `Feature type 'List'/'Json' not found` 说明安装的 datasets 比写缓存的版本旧（环境被降级），应回到 torch218，而不是转换缓存；某个条目的 `dataset_info.json` 不是合法 JSON 时报错并停止，不移动、不改写、不删除缓存条目，处理方法见 [docs/BASELINE_ENVIRONMENT.md](docs/BASELINE_ENVIRONMENT.md) 第 4 节。

### 训练平台作业：majob.sh（完整评测）

`majob.sh` 是正式完整评测入口，**每个节点执行一次**：先 main（47 个入口），再 NIAH（3 个入口，仅 32768）。两个阶段各自一次 `torch.distributed.run`、各用一个端口，输出分别在 `<output>/main/` 与 `<output>/niah/`；main 失败时返回非零并且不启动 NIAH。它不允许 `--suite/--tasks/--eval-suites/--include-path/--ruler-lengths/--ruler-pretrained/--max-seq-length` 等会改变协议的参数，只接受方法、预算、输出目录与调试用 `--limit`。

```bash
cd /data/lihourun/baselineForLogKV/H2O    # 不安装任何包；默认激活 torch218
bash majob.sh configs/qwen3_1.7b_32k_h2o.yaml --limit 4 --output outputs/h2o-32k-smoke   # 小样本检查
bash majob.sh configs/qwen3_1.7b_32k_h2o.yaml --output outputs/h2o-32k-full              # 全量
```

| 平台变量 | 用途 |
|---|---|
| `MA_NUM_GPUS` | 每节点 GPU 进程数；缺省依次使用 `NPROC_PER_NODE`、`LOCAL_WORLD_SIZE`、本节点可见的 CUDA 设备数；超过可见设备数时在启动 torchrun 前报错 |
| `MA_NUM_HOSTS` | 节点数；缺省使用 `GROUP_WORLD_SIZE` 或 1 |
| `VC_TASK_INDEX` | 节点 rank；缺省使用 `NODE_RANK`、`GROUP_RANK` 或 0 |
| `MA_VJ_NAME`、`MA_TASK_NAME`、`MA_MASTER_INDEX` | 主节点 DNS（`<作业>-<任务>-<序号>.<作业>`）；无作业名时使用 `MASTER_ADDR`，多节点禁止 localhost |
| `MASTER_PORT` | 只用于多节点：默认 6000，main 用 +1、NIAH 用 +2，可由 `EVAL_MASTER_PORT`、`NIAH_MASTER_PORT` 覆盖。单节点每个阶段用 `--standalone`，由 torchrun 绑定空闲端口，不会因固定端口被占用而失败 |
| `H2O_PYTHON` / `H2O_CONDA_ENV` | 直接指定解释器；否则激活 `/home/ma-user/anaconda3/bin/activate ${H2O_CONDA_ENV:-torch218}`。环境名不代表实际版本，以结果中的 `provenance` 为准 |

激活环境后、任何 CUDA 调用之前，脚本照搬 SemanticLogKV `eval.sh`/`majob.sh` 的运行库设置：把 `/usr/local/cuda-12.8/bin` 加到 `PATH` 前面，
`/usr/lib/x86_64-linux-gnu` 与 `/usr/local/cuda-12.8/lib64` 加到 `LD_LIBRARY_PATH` 前面，并设置同样的 `CUDA_DEVICE_MAX_CONNECTIONS`、`NCCL_*` 变量
（训练作业默认的 `LD_LIBRARY_PATH` 会先加载旧 libcuda，报 `driver ... too old (found version 11040)`）。随后用同一解释器执行一次 `torch.cuda.init()`：
失败时打印加载的 libcuda 路径、驱动 API 版本和 `LD_LIBRARY_PATH` 后退出，不启动 torchrun。`scripts/evaluate.sh` 使用同样的库路径。

脚本导出 `KV_BASELINE_EXPECTED_WORLD_SIZE=节点数×每节点 GPU`，评测入口发现实际进程数不同时报错。所有节点需读到同一路径的代码、Base、离线缓存，并写同一输出目录。
平台上建议设置 `TMPDIR=/tmp`，让进程内 map/filter 的临时文件落在节点本地盘。

## 64K / 128K 长文本（流式、同内存）

口径与 SemanticLogKV 的 `eval_long{64k,128k}_*.yaml` 相同（[规范第 6.1 节](docs/BASELINE_IMPLEMENTATION_GUIDE.md)）：`--context 64k|128k` 从
`configs/eval_suites.yaml` 取模型窗口（66560 / 132096）、YaRN（factor 2 / 4，原长 32768）与 RULER 长度（65536 / 131072）；`long` 阶段跑
BABILong qa1–qa5 与长文档困惑度（PG19 测试集的末尾 4096 个 token），`ruler` 阶段跑全部 13 个 RULER 任务，每任务前 100 条。BABILong 与困惑度的
任务文件逐字复制自 SemanticLogKV（`tasks/`，来源与哈希见 `tasks/SOURCE.json`），困惑度选出的文档缓存与 SemanticLogKV 共用。

| | 64K | 128K |
|---|---|---|
| 配置 | `configs/qwen3_1.7b_64k_h2o.yaml` | `configs/qwen3_1.7b_128k_h2o.yaml` |
| 预算字节（SemanticLogKV 该窗口的已分配持久缓存） | 2,216,205,824 | 2,403,505,664 |
| 每层每个 KV head 的条目（K、V 为 bf16，另有 fp32 累计分数，共 516 字节） | 19,173 | 20,794 |
| heavy hitters / 最近 token | 9,587 / 9,586 | 10,397 / 10,397 |

**流式 H2O**（`streaming: true`）：模型按 `prefill_chunk_size`（2048，与 SemanticLogKV 的 prefill_block 相同）逐块前向；每块读
[保留条目 + 本块（因果）]，把本块各 query 的注意力概率累加到每个条目的分数上，然后淘汰回预算：保留最近 `window_size` 个 token 与其余分数
最高的条目。解码每一步同样处理。任何时刻每层缓存不超过预算加一个块；按块前向时激活与打分工作区也只随块长增长（打分按 `score_chunk_size`
个 query 分块）。这是 H2O 原论文的 real-drop 规则用在分块预填充上；`window_size: half` 即原论文 heavy hitters 与最近 token 各占一半预算。
32K 配置仍是 KVCache-Factory 的语义（整段预填充后压缩一次、最近窗口 8），不受影响。

```bash
bash majob.sh configs/qwen3_1.7b_64k_h2o.yaml --output outputs/h2o-64k        # long 阶段，然后 ruler 阶段
bash majob.sh configs/qwen3_1.7b_128k_h2o.yaml --output outputs/h2o-128k
bash scripts/evaluate.sh configs/qwen3_1.7b_64k_h2o.yaml --suite ruler --limit 4 # 小样本检查
```

`LONG_PPL_DATA`（环境变量优先，否则配置的 `long_ppl_data`）指向 PG19 测试集；BABILong 读共享离线缓存，或 `BABILONG_DATASET` 指向的本地副本。
结果的 `cache_budget` 记录预算字节、条目数与固定分配的持久字节，`kv_compression` 记录实际保留条目与压缩比。

与 32K 结果相比的两点说明：32K 的默认预算 2048 条远小于 SemanticLogKV 在 32K 的已分配持久缓存（1,937.8 MiB，相当于每层每个 KV head
17,716 个 K/V 条目），两者不是同内存比较；KVCache-Factory 的最近窗口 8 对 H2O 偏弱（原论文为预算的一半）。代码本身未发现错误。

### 与 SemanticLogKV 横向对比

1. 在 SemanticLogKV 自己的项目里生成同一组样本的结果（以 NIAH 为例：单档 32K，`pretrained` 用同一个 Base 路径；main 阶段按其默认任务列表、不传 metadata）。本项目不读取、不调用 SemanticLogKV 的代码或配置，下面的命令在对方项目中执行：

   ```bash
   DIAG_ARGS='--limit 4 --metadata {"pretrained":"/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-1.7B-Base/","max_seq_lengths":[32768]}' \
     bash eval.sh exp/qwen1.7b-32k/arc_attach_alpha_beta_k12_b128_2k.yaml niah_single_1,niah_single_2,niah_single_3 none
   ```

2. （可选）把 H2O 的预算对齐到该结果在生成请求结束时的平均保留槽位数（按条目数对齐，不是字节）：

   ```bash
   bash scripts/evaluate.sh configs/qwen3_1.7b_32k_h2o.yaml --suite niah --limit 4 \
     --budget-from-result /path/to/semanticlogkv/eval_results_TIMESTAMP.json --output outputs/h2o-matched
   ```

3. 核对评测协议与实际测试输入一致，并并排输出分数、KV 保留率、速度和显存：

   ```bash
   python -m h2okv.compare_results /path/to/semanticlogkv/eval_results_TIMESTAMP.json \
     outputs/h2o-matched/niah/eval_results_RUNID.json outputs/fullkv-full/niah/eval_results_RUNID.json
   ```

   协议检查分两层：逐样本 doc/prompt/target 哈希与请求参数（含生成参数）必须一致；lm-eval 记录的 `limit`、各任务样本数、任务版本与任务设置（输出类型、fewshot、生成参数、分隔符）必须一致；本项目结果额外记录的窗口长度、tokenizer 哈希和 torch/transformers/datasets/pyarrow/lm-eval/tokenizers 版本若双方都有则必须一致，SemanticLogKV 自身结果缺这些字段时列为“未核对”。任一不一致直接报错。方法字段（后端、预算、权重哈希）单独列出，不参与判定。PyramidKV 分支的结果文件也可以一起传入。

`--method fullkv` 与 SemanticLogKV 的 `log_kv_dense_mode: true` 应给出几乎相同的 NIAH 分数；两者使用不同的 attention 实现，逐 token logits 可能有 bf16 级别差异。

## 输出

`--output` 目录（默认 `outputs/<method>-b<预算>`，decode 淘汰时追加 `-evict`；使用 `--suite` 时再进入 `<suite>/` 子目录）中：

| 文件 | 内容 |
|---|---|
| `resolved_eval_<run_id>.yaml` | 本次运行解析后的全部设置（方法参数、任务、窗口、缓存目录） |
| `eval_results_<run_id>.json` | 与 SemanticLogKV 相同的主字段，另含 `run_id`、`suite`、`model_backend`、`method_config`、`provenance`（权重/tokenizer/代码 SHA-256、git 提交、依赖版本、解释器、CUDA/驱动、各 rank 主机与 GPU） |
| `eval_results_<run_id>.kv_compression.csv` | 每次模型调用的 KV 槽位快照 |
| `eval_results_<run_id>.inference_metrics.xlsx` | 速度汇总、逐请求明细、按 prompt 长度分桶（需 pandas 与 xlsxwriter，torch218 自带） |
| `eval_results_<run_id>.csv` | 各任务的全部数值指标（NIAH 的指标名为长度，如 `32768,none`） |

KV 指标分三类分别报告：逻辑 KV 条目（`kv_compression`，ΣS/ΣD）、保留条目的 K/V 字节（逐请求 `retained_kv_bytes`，不含预留空位与打分工作区）、实际 CUDA 峰值显存（`inference_metrics` 的 `peak_memory_*`）。三者不能互相替代。

## 测试

CPU 即可运行，使用随机小模型，不下载任何权重或数据。在 torch218 或其副本中、项目根目录下运行，不设 `PYTHONPATH`、不安装本项目
（副本的建法见 [docs/BASELINE_ENVIRONMENT.md](docs/BASELINE_ENVIRONMENT.md) 第 1 节；副本只能证明 Python 层兼容）：

```bash
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python -m pytest -q
```

覆盖：Qwen3 与 Transformers 参考实现数值一致；LitGPT/HF 两种权重布局加载一致；带 cache 的分段 prefill/续写/逐 token decode 与整段前向一致；分块累计注意力与完整矩阵一致；H2O 保留结果与 KVCache-Factory 原始代码逐元素一致；decode 淘汰保持预算且淘汰最近窗口外分数最低的条目；请求截断、BOS、EOS、rolling 窗口、按 rank 分配；任务清单（47 main、33 LongBench、3 NIAH 仅 32768）、main 阶段不传 NIAH metadata、`--print-config` 在禁止 import torch/lm_eval/litgpt 等的情况下只读项目内 YAML、启动检查放行 torch218 的版本并拒绝过旧版本、`pyproject` 只有 torch218 满足的下限、`majob.sh` 的可见卡数默认值、CUDA 自检与库路径、单节点 `--standalone`、多节点的节点/端口/world size 解析与首阶段失败即停止、协议字段不一致时拒绝比较、运行编号不覆盖历史结果；以及一次经 lm-eval 的端到端运行（生成 + 选择题，H2O、H2O+decode 淘汰与 FullKV 结果通过输入一致性校验）。验证记录见 [docs/VALIDATION.md](docs/VALIDATION.md)。

## 注意事项

- 这是免训练方法，直接在原始 Base 上评测；SemanticLogKV 使用 CPT 后的权重，比较时需注明。
- H2O 的评分需要对整段 prompt 再算一遍注意力（分块），32K 时 prefill 明显慢于 FullKV；峰值显存包含单层完整 K/V 与 `score_chunk_size × L` 的打分工作区。
- `--decode-evict` 下 decode 用显式注意力（而非 SDPA）以获得注意力概率，decode 速度不能直接与默认模式对比。
- 槽位比例不等于显存比例；`query_head` 布局下保留率可能大于 1（每个 KV group 存多份）。
- 尚未在真实 1.7B 权重、真实离线缓存和 CUDA/多节点作业上运行，也没有全量结果；请先用 `majob.sh ... --limit 4` 确认端到端链路，再去掉 `--limit` 做全量。
