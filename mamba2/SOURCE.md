本目录的 LitGPT 子集、训练与评测驱动、自定义任务、长文本计划和数据准备工具来自 [HourunLi/LogKV 的 niahLogKV 快照](https://github.com/HourunLi/LogKV/tree/a126a1b3a11262a5dea85c0416b57753a44e9c6f)。保留上游 Apache-2.0 许可证及各文件原版权声明。

`eval_tasks/` 保留任务与指标，`long_eval_plan.py` 保留长测计划。适配集中在 `mamba_model.py`、`prepare.py`、`demo.py`、`eval.py`、`litgpt/config.py`、`litgpt/kv_compression.py` 和启动脚本。下载器沿用上游 requests/Hub 策略，支持普通模型文件，并选择 Hub 的普通文件回退模式。表格工具保留上游的列、评分映射和聚合公式，输入改为命令行指定的日志。

SSD 状态转移及门控采用 [Mamba-2](https://arxiv.org/abs/2405.21060)；两级固定分块扫描以 PyTorch 实现。骨干保留 Qwen3 的顺序残差块与 SwiGLU。8B 架构对应 [Qwen/Qwen3-8B-Base 配置](https://huggingface.co/Qwen/Qwen3-8B-Base/blob/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/config.json)。

## NVIDIA 原生模型

`fetch_nvidia.py` 的镜像重试策略参考 [LogKV a39b7b1](https://github.com/HourunLi/LogKV/blob/a39b7b19387907de86d6d23e198dcb61b881347a/unused/prepare_query_detector.py)（[Apache-2.0](LICENSE.md)）。本分支固定文件大小与 SHA256，默认校验 TLS，仅允许同站和签名 CDN 跳转，支持原地续传。

`range_download.py` 与多进程下载测试复用同批开发的 [Log-Linear 91866ef](https://github.com/HourunLi/baselineForLogKV/blob/91866ef8a3123eb9cfc554e839a766120d1f2941/lla_bench/range_download.py)（[Apache-2.0](LICENSE.md)）。此处保留独立副本，适配本分支导入路径，由 NVIDIA 下载器传入固定的镜像地址、文件摘要和请求函数。

[公开权重与分词器](https://huggingface.co/nvidia/mamba2-8b-3t-4k/tree/b915550c63ba9359f88f44d1f6a600d85af27302)使用 Apache-2.0。模型与数据见 [NVIDIA 技术报告](https://arxiv.org/abs/2406.07887)。原生训练窗口为 4096，32K、256K 和 1M 都是长度外推。

`nvidia_model.py` 按 [Megatron-LM df61e60 的纯 Mamba 层](https://github.com/NVIDIA/Megatron-LM/blob/df61e60bf5670b1196fcae2264311401d3bb82db/megatron/core/ssm/mamba_layer.py)和 [mixer 约定](https://github.com/NVIDIA/Megatron-LM/blob/df61e60bf5670b1196fcae2264311401d3bb82db/megatron/core/ssm/mamba_mixer.py)映射单分片发布权重。共 56 个残差块，无额外 MLP，投影顺序为 z、x、B、C、dt。门控后按 8 组做 RMSNorm，epsilon 为 1e-5。沿用本项目的 PyTorch SSD 扫描，跳连和门控缩放在 FP32 累加后转回 BF16。每层保留三个 BF16 卷积历史位置和 FP32 递推状态，合计每序列 238,321,664 字节。该精度及分块实现可能与官方融合内核有数值差异。评测无需安装 Megatron-LM 或 mamba-ssm。

The local host-memory helpers, streaming PPL, BABILong and RULER loaders and tests adapt [baselineForLogKV H2O aa8197c](https://github.com/HourunLi/baselineForLogKV/tree/aa8197cead736b30e2350d8beed08700f14743e0/kvbench/_vendor/niahlogkv) and the single-driver Gloo evaluation and test adapt [Infini-Attention e1c4f11](https://github.com/HourunLi/baselineForLogKV/tree/e1c4f1152cabd81898fe368fc89053de125360fc/lla_bench). Both derive from the [Apache-2.0](LICENSE.md) evaluator. Local imports, cache fingerprints and request dispatch preserve this branch’s tokenizer, original sample order and rank assignment. Temporary Arrow data and worker prompts use node-local temporary space. No other checkout is read at runtime.
