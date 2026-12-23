# BalanceKV（预填压缩版）

复用原始 Qwen3-8B-Base，无需 CPT。保留 Qwen3 的 Q/K 归一化和 RoPE，先做完整因果预填。每层按 KV 头选择真实位置，后续解码保留所有新 KV。长文本、主评测、NIAH 都用同一套 weightedbw，不读取答案位置。

## 方法与来源

推导与参数依据 [论文 §4.2](https://arxiv.org/html/2502.07861v3#S4.SS2)、[附录 B.2](https://arxiv.org/html/2502.07861v3#A2.SS2) 与 ksheth96/BalanceKV 在 `4ccee30a7ff1cbd490351214341de9718ed7a7ed` 的 [LongBench 入口](https://github.com/ksheth96/BalanceKV/blob/4ccee30a7ff1cbd490351214341de9718ed7a7ed/run_longbench.py#L169-L222)、[平衡采样](https://github.com/ksheth96/BalanceKV/blob/4ccee30a7ff1cbd490351214341de9718ed7a7ed/src/balanced_walk.py#L177-L265) 和 [权重及偏置](https://github.com/ksheth96/BalanceKV/blob/4ccee30a7ff1cbd490351214341de9718ed7a7ed/src/llama_forward.py#L109-L176)。该版本仓库未附许可证。本项目按公式独立实现，只依赖 PyTorch。

1. 原样保留首尾各 32 个位置。长度不超过 64 时，重叠位置只保留一次。中段两轮减半，每轮向下取整。块宽按论文取 256，作者脚本参数默认值为 128。
2. 各块补零后将 K 减去块均值。设中心化后的键为 C，核矩阵为 `exp(C Cᵀ / √d) ⊙ (V Vᵀ + 1e-8 + 0.025)`，即温度 1、β 为 0。首符号为正，后续以 `0.5 − 4 × Σⱼ<ᵢ kernel[i,j] × sign[j]` 与 [0,1) 均匀随机数比较。
3. 每个头跨块确定平衡截点，按整数权重稳定排序。第二轮计算核时，将前轮权重乘到 V。最终 K 保留原值，V 乘以两轮权重之积再除以 4。后续注意力仅给保留的中段 logits 加 `log(4)`。权重已计入 V，不常驻额外权重张量。
4. 每个请求的随机流从种子 42 开始，各层依次消费，消除分片顺序影响。作者脚本在模型初始化时设置生成器，跨请求的随机流顺序可能不同。多 token 的续写打分使用右对齐因果掩码。

## 预算与验证

令提示长度为 L，追加长度为 D，常驻逻辑条数为 `min(L, 64) + max(0, L−64)//4 + D`。BF16 全模型每位置为 `36 × 8 × 128 × 2 × 2 = 147456` 字节。128K 输入保留 32,816 个位置，KV 载荷约 4.507 GiB。追加 1,024 个位置后约 4.647 GiB，高于 P3 的 4.407 GiB。保持论文两轮协议，按实际字节比较。此方法随历史线性增长，不能用作严格对数存储的证据。

1M 输入仅压缩后 KV 载荷已约 36.007 GiB。保留完整因果预填的计算成本。平衡采样将每个 BF16 核矩阵限制在 512 MiB 内，续写评分按查询分块，避免同时展开 4,096 行及复制全部 GQA 历史。临时张量、模型权重和 CUDA 分配器仍会影响峰值。

运行 `python -m pytest -q tests/test_balance.py`。CPU 对照已核查固定版作者采样器的索引、权重、K/V，包括 BF16 的 8 个 KV 头和 128 维输入。另用单头 4 维的 1M 合成输入核对条数与续写有限性。实际 8B 显存、速度和评测分数仍需在 ModelArts 验证。
