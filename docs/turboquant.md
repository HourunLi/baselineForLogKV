# vLLM TurboQuant 4-bit NC 移植

固定 [vLLM v0.24.0](https://github.com/vllm-project/vllm/tree/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/model_executor/layers/quantization/turboquant) 的第三方实现。代码来源、许可证和移植范围见 [算子清单](../kvbench/tq_kernels/SOURCE.md)。[布局配置](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/model_executor/layers/quantization/turboquant/config.py) 选用 `turboquant_4bit_nc`。以同一个 LitGPT 模型执行预填和评分，复用本环境的 torch、Triton、flash-attn，不安装 vLLM 引擎。

在 RoPE 后使用归一化 Hadamard 变换和 Lloyd-Max 标量量化。两个索引打包成一个字节，并保存 FP16 原范数。解码时重新归一化质心向量。值向量按最小值和极差做 4-bit 线性量化，另存两个 FP16 参数。未加入 QJL。首尾各两层保留 BF16，其余 32 层按每位置每 KV 头 134 字节存储。模型共享旋转矩阵、码表及边界。CUDA 路径按最大缓存页数复用一份连续的 int32 索引，供各层切出槽位号、页号和递增序列长度，1M 档最多增加 4,198,404 字节。上述辅助张量合并计入 `shared_quantizer_bytes`，与 KV 载荷分列。

文档预填使用完整因果注意力。每层完成文档预填后写入量化缓存，随后追加问题并从问题末行预测首个答案。这样可以避免因算力分块改变初次预填精度。按每页 16 个位置取整。参照 [续写分派](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/v1/attention/backends/turboquant_attn.py#L705-L750)，最多 128 个新位置时按递增的可见长度读量化历史和新 KV，使用融合解码。更长的续写解包历史，再与本次 BF16 新 KV 做因果注意力。固定分派与实际 vLLM 引擎的动态批处理和分块可能不同，不能把运行时间当成整套 vLLM 服务的吞吐表现。

所有位置均保留。若一个请求正好用满 132,096 位置，KV 载荷为 6.236 GiB。1M 档为 49.548 GiB。后者还需要模型权重约 15.3 GiB、整层隐藏状态约 8 GiB，以及 CUDA 上下文、工作区、临时解包张量和评分 logits。A800 80GB 余量有限，优先验证 128K。未验证 1M 峰值，不应宣称与 P3 等预算。

`python -m pytest -q tests/test_turboquant.py` 覆盖位布局、最近质心、范数校正、跨页追加及 128/129 两侧的因果可见性。有 CUDA 时还检查 GPU 打包、解包与 GQA 解码。

## 续写优化与复核

长续写时直接将历史分块解到最终 BF16 缓冲，后缀填入当前块原始 K、V。沿用 FP16 逆旋转和原来的 NC 归一化顺序。每层省去两次全历史拼接。若历史恰为 1,048,576 个位置，8 个 KV 头，每层少复制 4 GiB 的历史数据，消除额外一张 2 GiB 全长张量与最终缓冲重叠的情形。实际峰值仍取决于运行阶段、工作区和分配器。

CPU 解包使用 256 项查找表，每次取出一对质心。单线程 PyTorch 2.11 CPU，16,391 个历史位置，2 KV 头、8 查询头、128 维、BF16，随机输入，与提交 `12066a2` 交替计时 8 次取中位数。历史解包由 40.9 降至 30.5 ms，追加单 token 并做 CPU 注意力由 53.9 降至 34.5 ms，追加 129 个位置并准备长续写 K/V（不计注意力）由 250.0 降至 228.0 ms。测试的打包字节和输出逐项相同。此为局部 CPU 样例，不能据此推测 A800 整体加速比。

本地用 Triton 3.7 CPU 解释器复查 1、21、5 个位置及跨页和跨块场景，含 8 KV 头、32 查询头。打包和解包与独立参考逐项相同。四个算子均可离线生成 SM80 PTX，未实测目标 Triton 3.6.0 或 A800。
