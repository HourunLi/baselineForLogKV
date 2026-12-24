# StreamingLLM baseline

## Query-agnostic 长评 · Qwen3-8B-Base · Ulysses P3/A6

在 ModelArts 的 torch218 环境中，每节点在当前分支根目录运行一次。

```bash
bash majob.sh configs/streamingllm_8b.yaml
```

使用原始 Qwen3-8B-Base 与配套 tokenizer，免训练。加 `--print-config` 可核对权重、任务、各层容量和预算。结果在 `outputs/StreamingLLM/query_agnostic/base/`。默认每个任务最多 100 条，缺数据或识别不到问题边界时停止。

只跑 32K、64K、128K、256K、512K、1M 的长评。每档的 `long*/main` 包含 BABILong、长文 PPL、Books 各曲线点、四轮 NIAH、LongBench v2 和支持到 256K 的 InfiniteBench。`long*/niah` 跑 RULER，SQuAD 至 128K，后续各档 12 项。共 12 个阶段，独立 main 主评测关闭。

### 长评的主机内存

在 torch218 的 lm-eval 0.4.11 中，rank 0 按小批构造请求，评分与输出按需从原数据读取文档。零样本任务不再提前复制示例集，BABILong 的两个固定示例保留。完整样本、输入哈希、指标和两份 JSON 都保留。只对核验过的 Qwen3 tokenizer 在独立单词边界分段，其他词表或无安全分界的文本沿用整段编码。

512K/1M RULER 冷缓存逐条写入，已有缓存可复用。PPL、Books 和手工 JSON 版 BABILong 使用本地临时 Arrow 文件，InfiniteBench 的渲染文本按需暂存。请为节点临时目录留出磁盘空间，内存文件系统会占用主机内存。原始数据与共享缓存无需清理。

日志中的 `[host-memory]` 会列出进程当前与历史峰值 RSS、容器当前与峰值字节及内存事件。容器峰值包含其他进程及可回收的文件页，跨阶段可能累积。若发生超时，结合缺席 rank 的日志与 OOM 事件定位。

### 长评加速

多卡评测由 rank 0 在发送并释放远端分片后，预取一批请求，与当前批推理重叠。原始分片、样本顺序及随机流保持不变。长文档按原来的 2,048 token 分块处理，无需 logits 的块仍更新最后一层缓存，跳过该层不用的输出投影和 MLP。

文档阶段在预留区足够时滑动按时间排列的视图，只搬移四个 sink。预留区不足时使用原来的完整窗口拼接。冻结时恢复全部交互空间，保留原始绝对位置和窗口边界。

### 缓存与评分

使用 4 个固定起始位置和按预算计算的近期窗口。参考 [LogKV/swa 的 SinkWindow](https://github.com/HourunLi/LogKV/blob/e17a5bcf6e13027cea989bfb5a5f1366b9c137e7/litgpt/sinkwindow_cache.py) 逐行限制文档注意力，沿用真实位置写入 post-RoPE K。此处是 StreamingLLM 风格的 SinkWindow 变体，未做原论文的缓存位置重映射。1.7B 训练配置中的 16 个起始位置不适用于此实验。

保留原模板、整段分词、原截断规则、YaRN、生成停止和计分方式。控制变量是截断后实际送入的文档 token。跨界 token 归入问题。以最多 2,048 个 token 一块流式处理文档，之后冻结文档 KV。问题、选项提示、生成历史及 PPL 续文只追加，无法改变文档选择。四轮问题共享同一份缓存。原始文档相同但问题长度不同时，基准的截断仍可能产生不同的文档 token，应对照 `document_sha256`。

Math.Find 同时含前置和后置问题。先独立缓存列表，再隔离编码前置问题，两段互不可见。RoPE 原点平移到列表开头，保留相对距离。最后的问题能读取两段缓存。该子任务的注意力可见性有变化，结果中 `isolated_question_prefix=true`，比较时应对齐此处理。

`kv_compression.samples` 保存原输入哈希、实际文档哈希、边界类型、问题长度、是否读到压缩历史、逻辑保留槽及常驻字节。`cache_budget` 中常驻分配包含 BF16 K/V、预留空间及方法特有的常驻张量，共享 RoPE 和临时工作区另计。RULER 预留 1,024 个交互位置，其他长评预留 4,352 个以容纳 4,096 token 的 PPL 续文。各阶段在读取样本前固定预算。实际显存峰值看 `inference_metrics`。

| 长度 | P3 字节上限 | 长评非 RULER 分配字节 | RULER 分配字节 | 目标压缩率 |
|---|---:|---:|---:|---:|
| 32K | 3,233,008,512 | 3,232,972,800 | 3,232,972,800 | 1.54× |
| 64K | 3,984,425,856 | 3,984,408,576 | 3,984,408,576 | 2.46× |
| 128K | 4,731,709,824 | 4,731,568,128 | 4,731,568,128 | 4.12× |
| 256K | 5,474,874,240 | 5,474,746,368 | 5,474,746,368 | 7.09× |
| 512K | 6,222,144,384 | 6,222,053,376 | 6,222,053,376 | 12.45× |
| 1M | 6,222,144,384 | 6,222,053,376 | 6,222,053,376 | 24.87× |

上表按 [Ulysses P3](https://github.com/HourunLi/LogKV/blob/37df00c50e0e1e0a1cf651f889c20cdbd7e11210/exp/qwen8b-32k/eval_ulysses_p3_full.yaml) 的真实常驻张量和包含 1,024 个生成位置的窗口计算，启动时核验分配。评测实现来自 [baselineForLogKV 的 8B 评测器](https://github.com/HourunLi/baselineForLogKV/tree/3b103948d12db1f28aa2e5d5e0fac5c681d34249)，来源和改动见 [SOURCE.json](kvbench/_vendor/niahlogkv/SOURCE.json)，随附 [Apache-2.0 许可证](kvbench/_vendor/niahlogkv/LICENSE.md)。可用 `python -m tests.smoke_query_agnostic` 跑小模型合成样本。
