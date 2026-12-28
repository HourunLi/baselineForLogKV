本目录的 LitGPT 子集、训练与评测驱动、自定义任务、长文本计划和数据准备工具来自 [HourunLi/LogKV 的 niahLogKV 快照](https://github.com/HourunLi/LogKV/tree/a126a1b3a11262a5dea85c0416b57753a44e9c6f)。保留上游 Apache-2.0 许可证及各文件原版权声明。

`eval_tasks/` 保留任务与指标，`long_eval_plan.py` 保留长测计划。适配集中在 `mamba_model.py`、`prepare.py`、`demo.py`、`eval.py`、`litgpt/config.py`、`litgpt/kv_compression.py` 和启动脚本。下载器沿用上游 requests/Hub 策略，支持普通模型文件，并选择 Hub 的普通文件回退模式。表格工具保留上游的列、评分映射和聚合公式，输入改为命令行指定的日志。

SSD 状态转移及门控采用 [Mamba-2](https://arxiv.org/abs/2405.21060)；两级固定分块扫描以 PyTorch 实现。骨干保留 Qwen3 的顺序残差块与 SwiGLU。8B 架构对应 [Qwen/Qwen3-8B-Base 配置](https://huggingface.co/Qwen/Qwen3-8B-Base/blob/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/config.json)。

## NVIDIA 原生模型

[Hybrid 8B 128K 固定权重](https://huggingface.co/nvidia/mamba2-hybrid-8b-3t-128k/tree/9083d98f63eab81ef260a24317dcf95581c96165) 的 56 层顺序和张量形状按单分片元数据核对。实现参考 [NVIDIA 技术报告表 6](https://arxiv.org/abs/2406.07887) 与 [Megatron-LM df61e60 层分配](https://github.com/NVIDIA/Megatron-LM/blob/df61e60bf5670b1196fcae2264311401d3bb82db/megatron/core/ssm/mamba_hybrid_layer_allocation.py)、[分组投影布局](https://github.com/NVIDIA/Megatron-LM/blob/df61e60bf5670b1196fcae2264311401d3bb82db/megatron/core/transformer/attention.py#L469-L512)（[Apache-2.0](LICENSE.md)）。`nvidia_model.py` 映射 315 份 BF16 张量，跳过 64 份 Transformer Engine 训练元数据。24 个 SSD 层、28 个 4 倍宽 GELU MLP 和 4 个 GQA 各自使用预 RMSNorm 和独立残差，无位置编码。零基第 10、22、33、45 层由 `hybrid_attention.py` 按每组 4Q、1K、1V 解包，后续预填按已写前缀右下对齐因果掩码。运行时仅需现有 PyTorch 及评测环境。

`fetch_nvidia.py` 的镜像重试策略参考 [LogKV a39b7b1](https://github.com/HourunLi/LogKV/blob/a39b7b19387907de86d6d23e198dcb61b881347a/unused/prepare_query_detector.py)（[Apache-2.0](LICENSE.md)）。本分支固定文件大小与 SHA256，默认校验 TLS，仅允许同站和签名 CDN 跳转，支持原地续传。

`range_download.py` 与多进程下载测试复用同批开发的 [Log-Linear 91866ef](https://github.com/HourunLi/baselineForLogKV/blob/91866ef8a3123eb9cfc554e839a766120d1f2941/lla_bench/range_download.py)（[Apache-2.0](LICENSE.md)）。此处保留独立副本，适配本分支导入路径，由 NVIDIA 下载器传入固定的镜像地址、文件摘要和请求函数。

[公开权重与分词器](https://huggingface.co/nvidia/mamba2-8b-3t-4k/tree/b915550c63ba9359f88f44d1f6a600d85af27302)使用 Apache-2.0。模型与数据见 [NVIDIA 技术报告](https://arxiv.org/abs/2406.07887)。原生训练窗口为 4096，32K、128K、256K 和 1M 都是长度外推。

`nvidia_model.py` 按 [Megatron-LM df61e60 的纯 Mamba 层](https://github.com/NVIDIA/Megatron-LM/blob/df61e60bf5670b1196fcae2264311401d3bb82db/megatron/core/ssm/mamba_layer.py)和 [mixer 约定](https://github.com/NVIDIA/Megatron-LM/blob/df61e60bf5670b1196fcae2264311401d3bb82db/megatron/core/ssm/mamba_mixer.py)映射单分片发布权重。共 56 个残差块，无额外 MLP，投影顺序为 z、x、B、C、dt。门控后按 8 组做 RMSNorm，epsilon 为 1e-5。PyTorch 与可选 Triton 路径均按两级分块执行 SSD，跳连和门控缩放在 FP32 累加后转回 BF16。每层保留三个 BF16 卷积历史位置和 FP32 递推状态，合计每序列 238,321,664 字节。评测无需安装 Megatron-LM 或 mamba-ssm。

`triton_step.py` 适配 [state-spaces/mamba 的 selective_state_update](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/selective_state_update.py#L95-L132) 与 [layernorm_gated](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/layernorm_gated.py#L78-L105)，来源提交 `e9594ce1c732d97440f0332fdc43170a2294dbfa`，保留[上游 Apache-2.0 许可证](LICENSE.mamba)及版权声明。针对本项目的状态轴顺序、每组 16 头和固定维度精简派发，外置 FP32 步长和衰减计算，合并历史输出、跳连和两次舍入。无需引入外部项目代码或二进制扩展。

官方[组合扫描](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_combined.py#L343-L390)支持 FP32 状态，但其[块内乘法](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_chunk_scan.py#L117-L150)会将部分中间量转回输入精度，[跨块递推](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_state_passing.py#L72-L84)逐块推进。本地 `triton_ssd.py` 按原有 `ssd_scan` 实现 8 × 64 分块，沿用 FP32 矩阵乘法并对共享 B、C 分组布局。自检和测速方式参考 [Infini-Attention c6f6325](https://github.com/HourunLi/baselineForLogKV/tree/c6f632575e5e5f381b79290c6a928dda6aba8149/infini_attention)（[Apache-2.0](LICENSE.md)），本地适配为推理状态、原生分词器和预填后连续解码验证。

四档对照为 [Ulysses P3/A6](https://github.com/HourunLi/LogKV/tree/37df00c50e0e1e0a1cf651f889c20cdbd7e11210)，按 BF16 实际分配计量，参见[分层缓存记录](https://github.com/HourunLi/baselineForLogKV/blob/aa8197c/kvbench/budget.py#L1-L14)。128K 使用窗口 132,096，单层 131,436,384 字节乘 36 层为 4,731,709,824 字节。对照常数和任务清单均在分支内，运行时无需其他仓库。

The local host-memory helpers, streaming PPL, BABILong and RULER loaders and tests adapt [baselineForLogKV H2O aa8197c](https://github.com/HourunLi/baselineForLogKV/tree/aa8197cead736b30e2350d8beed08700f14743e0/kvbench/_vendor/niahlogkv) and the single-driver Gloo evaluation and test adapt [Infini-Attention e1c4f11](https://github.com/HourunLi/baselineForLogKV/tree/e1c4f1152cabd81898fe368fc89053de125360fc/lla_bench). Both derive from the [Apache-2.0](LICENSE.md) evaluator. Local imports, cache fingerprints and request dispatch preserve this branch’s tokenizer, original sample order and rank assignment. Temporary Arrow data and worker prompts use node-local temporary space. No other checkout is read at runtime.
