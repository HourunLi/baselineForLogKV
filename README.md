# Qwen3-8B-Base + DeepSeek V4-Flash attention

本分支用 Qwen3-8B-Base 初始化 embedding、36 层 MLP、块级 RMSNorm 和 LM head，替换全部注意力后继续训练。36 层沿用 V4-Flash 的配置顺序，前两层为纯滑窗，之后交替 17 个 CSA4 和 17 个 HCA128。所有层的局部窗口均为 128。完整模型有 10,929,049,984 个参数。

训练、权重、任务、预算统计和验证范围见[实现与运行说明](docs/DEEPSEEK4.md)。原 Hybrid-CSA4 项目的平台入口已移至 `scripts/hybrid_csa_majob.sh`，其运行说明见 [Hybrid CSA4](docs/HYBRID_CSA.md)。

## 复用 DeepSeek4 CPT 权重评测

在 ModelArts 的项目根目录，每节点执行所选命令一次。以下命令只评测，沿用 `DEEPSEEK4_OUTPUT_DIR` 或 [8B 配置](configs/deepseek4/qwen8b.yaml) 的 `output_dir`。该目录需有完整导出的 `training.json`、`lit_model.pth`、`model_config.yaml`。加载时校验权重、架构与 Base tokenizer。

```bash
# 32K、64K、128K、256K、512K、1M，每档 main 和 RULER，每任务最多 100 条
bash majob.sh eval --ulysses long

# 只跑 32K、256K、1M 的全部长评任务，6 个阶段共 54 个入口
bash majob.sh eval --ulysses long --lengths 32k,256k,1m

# 原生 32K 主评测，49 个 main 入口和 20 个 NIAH 入口，默认不限样本
bash majob.sh eval --ulysses main
```

保留 CPT 的 128-token 局部窗口、CSA4、HCA128 和共享 K=V，以 [Ulysses K48 Hybrid，P1024，B′=182](https://github.com/HourunLi/LogKV/blob/4f39a5c16d5e81e4df080180648c3269fc59f2b2/exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k48_p1024_hybrid.yaml) 实际常驻字节为上限。V4 原生缓存用量更低。[预算表](docs/DEEPSEEK4.md#缓存和验证)分别列出两种字节压缩率。命令末尾加 `--print-config` 可查看计划。

在 A800（SM80）上自动检测 Triton 注意力和 CSA 打分，无需安装 FlashMLA。在 Hopper（SM90）上保留官方 FlashMLA 预填充和 Triton 打分。查看启动日志的 `V4 inference` 可确认[实际后端和自检结果](docs/DEEPSEEK4.md#推理加速)。自检未通过时告警，相关运算走 BF16 PyTorch。启动器不安装依赖。

结果写到 CPT 目录的 `evaluation/ulysses-k48-p1024-hybrid/`。长评写入 `long<长度>/{main,niah}/`，主评测写入 `main/` 和 `niah/`。显式选择三档时，默认在 `32k-256k-1m/` 子目录下保存各档结果，避免与六档任务冲突。已有阶段目录受保护，复跑可用 `--output` 指定新的输出根目录。

## 训练与原始评测流程

在已有的 8B `niahLogKV` 平台作业环境中，切到 `deepseek4` 分支，每节点运行一次：

```bash
bash majob.sh all
```

入口继承参照作业的 `LONG_PPL_DATA`、`LONG_PPL_BOOKS` 和其余离线数据设置，按顺序执行环境与数据检查、对照作业的 ProLong 分片核验、全模型 CPT、32K 主线和 32K–1M 六档评测。完整模式要求全部受支持的套件，任一阶段失败即停止。默认配置与 8B LogKV 对齐：32,768 上下文、全局 batch 128、2,000 次优化器更新，共 8,388,608,000 个训练 token。8 卡时每卡 micro-batch 为 1，累积 16 次。训练每 400 步保存可恢复断点，中断后用同一命令和输出目录续训。

```bash
# 仅查看完整任务计划，无需 GPU 或权重
python -m deepseek4.evaluate --full --print-config
python -m deepseek4.budget

# 在平台上只检查环境与数据
bash majob.sh check
```
