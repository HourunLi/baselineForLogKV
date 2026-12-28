# Cascading KV Cache 复现说明

本项目按 [jeffwillette/cascading_kv_cache 固定版本](https://github.com/jeffwillette/cascading_kv_cache/tree/76c89a4b5d09071ddba3992a0dac05937c6022e9) 的方法独立实现 [级联缓存](../kvbench/cascade.py) 和 [注意力分数核](../kvbench/cascade_flash.py)。该提交未附仓库级许可证，本项目没有复制上游源码。直接评测 Qwen3-8B，保留原权重及 Q/K 归一化，无需 CPT。

## 对照口径

- 沿用 [passkey 评测参数](https://github.com/jeffwillette/cascading_kv_cache/blob/76c89a4b5d09071ddba3992a0dac05937c6022e9/test-passkey.bash#L20-L43)，使用 64 个受保护的起始位置、8 级等宽 FIFO、pow2 调度及组内最大分数。预填每 4,096 个位置更新一次，末块按实长更新。当前块可见全部已有缓存及本块内的因果前缀。最后一块更新完成即冻结文档及 EMA，提问与解码在预留区依次追加，不能再淘汰文档。
- 按[作者缓存规则](https://github.com/jeffwillette/cascading_kv_cache/blob/76c89a4b5d09071ddba3992a0dac05937c6022e9/cascade/models/cascading_cache.py#L434-L738)先填满各级，首次溢出仍推进所有级。此后第 i 级仅在非 sink 的零基时间步为 2ⁱ 的倍数时入队，满时把最旧项交给下一级。其余到达项与本级最新项竞争，分数相同则保留到达项。相邻级频率相差两倍，故可以分组并行比较，无需 Python 逐 token 更新。
- 缓存按时间顺序存储 RoPE 前的 K 和原始 V。文档阶段每轮按[紧凑缓存位置重新编码](https://github.com/jeffwillette/cascading_kv_cache/blob/76c89a4b5d09071ddba3992a0dac05937c6022e9/cascade/models/cascade_attention.py#L124-L165)，新块位置从已存条数开始。冻结后普通追加沿用紧凑时间轴。Math.Find 的前置问题在文档冻结后单独计算，只能看到其自身的因果前缀。它物理上存于文档之后，RoPE 位置为 −P 到 −1，P 为其长度。末尾问题可以读取前置问题和文档。
- 每个查询头对因果注意力的每列累加 `(1−β) × β^(T−1−r) × P[r,j]`，β 为 0.9999999，r 从零计，T 为本次块长。每个 KV 头取其查询组的最大累加分数。旧条目的原分数乘以 β^T 后再加本轮分数。sink 不竞争。
- 上游[预填内核](https://github.com/jeffwillette/cascading_kv_cache/blob/76c89a4b5d09071ddba3992a0dac05937c6022e9/cascade/models/flash_attention.py#L66-L101)根据已读块数估算分母，之后的[历史分数切片](https://github.com/jeffwillette/cascading_kv_cache/blob/76c89a4b5d09071ddba3992a0dac05937c6022e9/cascade/models/cascade_attention.py#L209-L248)从包含 sink 的起点开始。本实现使用完整的归一化分母并跳过 sink，分数和淘汰轨迹可能与该版本的 Flash 路径有差异。建议论文标注为 **Cascading KV Cache（Qwen3 适配，精确归一化 EMA）**。

## 字节与临时开销

令 C 为每层每个 KV 头的总容量，C−64 应能被 8 整除。Qwen3-8B 全模型缓存字节为 `36 × 8 × (512 × C + 2 × (C−64))`。其中 K/V 和非 sink 分数均为 BF16。128K 档按 P3 的 4,731,709,824 B 上限，C 取 31,960，固定预留 R 个交互槽后，文档每级容量为 (C−64−R)/8。main 的 R 为 4,352，每级 3,443；niah 和 Turns 的 R 为 1,024，每级 3,859。预留区对应的 EMA 存储仍计入总预算，冻结后不再更新。单层实测张量分配 131,418,496 B，36 层合计 4,731,065,856 B。共同的 RoPE 表、模型权重以及工作区另计。

冻结后 CUDA 通过 FlashAttention 的右下对齐因果掩码读取缓存，无需再计算 EMA。文档阶段 CUDA 多 token 路径使用 [flash-attn 2.8.3](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py#L780-L830) 返回的行对数归一化常数。关闭 dropout，Triton 分块重算 QK 并按列累积 FP32 分数，增加了一次 QK 计算，无需展开整张注意力矩阵。CPU 和单 token 使用分组 PyTorch 算子。当前层拼接、重新旋转、选择和搬运 KV 仍需临时显存，峰值须单独实测。

## 验证

运行 `python -m pytest -q tests/test_cascade.py`。测试覆盖标量队列、同分竞争、块边界、RoPE、GQA、分数、重置、BF16 容量及 CUDA 预填。CPU 另用 8 组模拟 256 个 4,096-token 块的索引更新，检查顺序、容量和受保护位置。此项没有运行完整模型。

在临时 Triton 3.7 CPU 解释器中，用 4 组小张量验证了列分数核，另将作者更新核的标量转换和设备选择适配解释器，并将负余数写法改为非负回绕。用相同输入分数对照两个 8 级缓存的 18 个检查点，保留索引一致。已离线生成 BF16 的 sm_80 PTX。尚未在 ModelArts 的 A800、Triton 3.6 或完整权重与数据集上验证。

### 增量更新核查

未满时将当前块写入原有空位，注意力直接读取有效区间，避免用 `cat` 复制已存的 K/V。容量已满且某一级只收到一个不推进队列的候选时，该级只有最新位置可能替换。此时保留更早的 K/V 原位，继续更新其 EMA，重排时只写可能变化的尾部。例如 128K main 的非 sink 时间步为奇数时，每头搬动 3,444 个位置，整体重排则需搬动 27,544 个。单 token 注意力直接复用分组矩阵乘法和归一化结果，省去单行的幂次计算、零填充与归约。首次溢出仍按原方案整体推进。

下列历史测量仅覆盖未划分预留槽的级联更新核。与提交 `03f09fe` 做本地单线程 CPU 对照，FP32 和 BF16 各 284 次混合预填与解码调用，输出、有效 K/V 和 EMA 逐位相同。单层缩小模型（2 个 KV 头、8 个查询头、维度 128、容量 31,960、BF16）每轮连续追加 12 个位置，交替测试取 6 轮中位数。已存 10,500 位置时每步约 17.8 → 15.7 ms，容量已满后约 100.8 → 81.0 ms。该计时只覆盖本机 CPU 上的缓存与注意力，不能外推到 A800 或端到端吞吐。
