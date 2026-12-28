# KVzip 主评测、长文本与多轮复用

适配 [snu-mllab/KVzip 5d8472975d286e3da6b52178af39d18904330c0d](https://github.com/snu-mllab/KVzip/tree/5d8472975d286e3da6b52178af39d18904330c0d)，
保留 [MIT 许可证](../kvbench/licenses/kvzip/LICENSE)。使用共同的 Qwen3-8B Base 权重和分词器，无需 CPT。
本地的 [重建、评分与淘汰函数](../kvbench/kvzip.py) 只依赖 PyTorch。

## 评测边界

LongBench v2、RULER、BABILong 和 InfiniteBench 只对文档执行重建与筛选。随后追加问题和选项，使用问题末行预测首个目标。PPL 和 Books 保留原任务的 4,096 token 尾部作为目标，在筛选完成后输入最后一个条件 token。目标 token 不参与筛选。

Turns 先压缩独立文档，再加入第一轮问题。在同一文档的后续轮次中保留问题与回答，遵循上游 [update_cache=True](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L252-L284)。若评测器只提供整段 prompt，并且问题已在其中，该结果不能作为未知问题下的多轮复用证据。

## 实现与原作的差异

1. 沿用 [self_task](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L194-L246) 的英文重建提示，每段 2,000 个文档 token，第二段起在提示后附上前一段最后 8 个 token。为适配 Base 模型，不插入聊天模板、系统前缀、助手后缀、BOS 或 EOS，受保护系统 token 数为零。
2. 文档以完整因果注意力预填。各段回放的位置均从完整文档末尾开始。模型前向可看整份文档和本段因果前缀，段间互不可见，重建 token 不进入后续对话缓存。逐层调度允许本层算完重建分数后就压缩，避免同时保留所有层的全长 KV。
3. [重要性评分](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/score.py#L36-L68) 使用经过 Q/K 归一化和 RoPE 的向量。对每个回放查询，softmax 分母只包括对应的原文分段与当前回放的因果前缀。保持模型精度，取全部回放查询和同组 GQA 头上的最大值，得到各 KV 头、各原文位置的分数。一次最多处理 256 个查询，分块只影响中间张量大小。
4. 采用 [uniform](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/score.py#L101-L118) 的逐头 top-k 与 [evict](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/kvcache.py#L123-L178) 的实际删除。使用共同预算给出的整数容量代替浮点保留比例，按原文顺序紧凑存放。各头长度相等，直接用 gather，无需上游可变长缓存的 CUDA 扩展。该口径与原作默认的跨层跨头全局阈值有差异。

## 对照与成本

当文档与固定交互预留之和未超过逐头预算时，全部 KV 都会保留。此时省去无淘汰作用的回放和评分，实际回放位置数记为零。逐头 KV 容量不含临时分数和回放工作区。比较时须计入原文预填、各段重建与筛选的耗时、峰值显存，以及保留历史增长后的实际缓存字节。只比较首轮压缩后 KV 会遗漏交互历史。重建每段都要读取整份文档，长文本上的总计算量仍随文档长度近似二次增长。

本地单测可运行 `python -m pytest -q tests/test_kvzip.py`。另在 CPU 直接取固定提交的 `self_task`、`KVScore._get_score` 和 `_threshold_uniform` 对照。使用空模板和测试分词器，7 个文档长度的回放输入逐项一致。BF16 和 FP32 各 3 组随机张量中，BF16 分数完全一致，FP32 最大绝对差为 8.20 × 10⁻⁸，6 组保留的 K、V 逐项一致。该验证覆盖分块打分与筛选，未运行 A800、真实 8B 权重或完整多轮评测。

## 评分开销复核

同一分词器、设备和 token 类型只编码一次两段固定提示。复用的内容不含文档、上一段末尾的 8 个 token 或任何问题。逐块评分保持完整 softmax 分母，复用当前块的因果掩码，对尾部不可见区直接填入相同的最小值。缩放和 softmax 写回同一张分数矩阵。以 32 个查询头、256 行、2,000 个原文位置和 2,021 个回放位置为例，单张 BF16 分数矩阵约 62.8 MiB，省去一张同形状的显式概率张量。CUDA 保持原矩阵乘法形状并跨块复用展开后的 K。上述数字仅涉及显式评分张量，完整模型峰值须实测。

CPU BF16 将同一 KV 头的查询组折叠进矩阵行。与修改前版本对照，2 个 KV 头、8 个查询头、128 维下，31、255、256、257、512、814 和 2,021 个回放位置分别使用 FP32 和 BF16，14 组随机输入得到的分数及 top-k 索引逐项一致。单线程、2,021 个回放位置、3 次交替测量的 BF16 分数计算中位数为 2,184 ms 和 845 ms，仅计单层单段评分。模型前向仍要读完整文档。新增 CUDA 等价性测试在本机跳过，A800 速度和峰值未实测。
