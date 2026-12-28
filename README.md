# Mamba-2 官方 8B 与 Qwen3 迁移版

## NVIDIA Mamba-2-Hybrid 8B 128K

### ModelArts 快速启动

已下载 Hybrid 权重时，在原有的 `Mamba2` 分支目录拉取一次代码。以下命令均从含 `majob.sh` 的仓库根目录执行。若作业已自动进入代码目录，可省略 `cd`。

```bash
cd /data/lihourun/baselineForLogKV/Mamba2
git pull --ff-only
```

**单机单卡 A800 smoke**。在 ModelArts 提交以下启动命令。脚本自动激活 `torch218`，复用已下载的权重和分词器，无需准备评测数据。

```bash
bash Mamba2-Hybrid-A800-smoke.sh
```

[Smoke 脚本](Mamba2-Hybrid-A800-smoke.sh) 为每档启动独立进程，预热后用一条合成文本做完整预填，再解码 32 步。Triton 或 Flash SDPA 自检失败、调用次数不符时立即停止。作业日志应依次出现 `[PASS] 32K`、`[PASS] 128K`、`[PASS] 256K` 和 `[PASS] 1M`。

每行包含预填耗时、预填和解码吞吐、每步解码耗时与内存用量（GiB）。`GPU_alloc` 和 `GPU_reserved` 为预热后 PyTorch 的显存分配与保留峰值，`cache` 为常驻缓存。`CPU_sampled` 从分词到解码每 50 ms 采样进程 RSS，`CPU_with_load` 为包含权重加载和预热的进程峰值。正式评测构建数据集及多卡汇总的额外开销需在真实作业中测量。

**四档正式长测**。另提交一次作业，在每个节点执行一次以下命令。

```bash
bash majob.sh exp/nvidia_hybrid_128k.yaml
```

只查看任务、窗口和输出路径时，运行以下命令。预览不会加载权重或启动评测。

```bash
bash majob.sh exp/nvidia_hybrid_128k.yaml --print-config
```

### 权重与评测设置

入口复用此前下载的 [NVIDIA Hybrid 128K](https://huggingface.co/nvidia/mamba2-hybrid-8b-3t-128k/tree/9083d98f63eab81ef260a24317dcf95581c96165) 目录 `/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/nvidia/mamba2-hybrid-8b-3t-128k`，其中包含 `nvidia.json`、原生 Megatron 单分片、SentencePiece 和转换好的快速分词器。各节点先校验一次 SHA256，分阶段启动时检查文件是否变更。缺少文件或混用纯版会停止。全程离线，无需重训、转换权重或安装新包。

[Hybrid 配置](mamba2/exp/nvidia_hybrid_128k.yaml) 沿用 `nvidia_3.yaml` 的长测清单、数据和打分，每任务上限 100。32K、128K、256K、1M 分别有 19、19、18、17 个入口，共 73 个，各自分长测 main 和 NIAH 两阶段运行。默认输出为 `/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-mamba2/nvidia-hybrid-8b-3t-128k/long-4`。自定义权重目录和正式评测输出目录时，分别将 `NVIDIA_MAMBA_HYBRID_DIR` 和 `NVIDIA_MAMBA_HYBRID_RESULTS` 设为绝对路径。

如需单独离线校验权重及分词器，在 `torch218` 中运行以下命令。Smoke 和正式长测启动时均自动校验，可跳过这一步。

```bash
python mamba2/fetch_nvidia.py --verify nvidia/mamba2-hybrid-8b-3t-128k
```

模型的 24 个 SSD 层沿用下文的 A800 Triton 自检和后备路径。4 个完整注意力层用 PyTorch Flash SDPA，按 8 个 KV 头保存历史。每阶段加载后在首个注意力层的实际窗口末端检查分块预填和单步解码。CUDA 缺少所需 Flash 内核时会停止，避免生成巨型掩码。预填计算量仍随长度平方增长。各题复用 KV 空间，只读取本题写入的前缀。rank 0 沿用分批构造请求和本地临时文件，各 rank 按 NVIDIA 词表允许的边界分块处理长文本。

训练长度为 131,072，256K 与 1M 属于外推。每档另留 1,024 个生成位置，日志中的 `extrapolation` 按上下文档位判断，`observed_beyond_trained_context` 按实际送入模型的最长序列判断。1M 窗口单序列分配 17,196,646,400 字节 BF16 KV 和 102,137,856 字节卷积与递推状态，合计约 16.11 GiB，不含权重、激活及工作区。报告单列已用 KV、分配字节和推理峰值。KV 保留率只统计 4 个注意力层，LogKV P3 字节仅供参照。

### 可选的 Hybrid 下载与断点续传

**已有完整权重可跳过本节。** 只在可访问 HF Mirror 的准备机上执行。下载器的默认模型是纯版 4K，单改 `--out` 仍会下载纯版。下方命令在独立进程中选定 Hybrid 的版本和校验值，最多使用 16 个进程。中断后保持相同目录并重复执行，避免对同一目录并发启动多个下载任务。

```bash
(
set -e
cd mamba2
python -u -c '
import os
from pathlib import Path
import fetch_nvidia as f

f.REPO, f.REVISION, f.FILES = f.HYBRID_REPO, f.HYBRID_REVISION, f.HYBRID_FILES
out = Path(os.getenv("NVIDIA_MAMBA_HYBRID_DIR") or f.CHECKPOINTS / f.HYBRID_REPO)
os.environ.pop("NVIDIA_VERIFIED_FILES", None)
f.prepare(out, workers=16, verify_ssl=True, force=False)
f.verify(out, f.HYBRID_REPO)
print("Hybrid SHA256 校验通过", out)
'
)
```

下载从 `hf-mirror.com` 发起，允许镜像返回的受支持签名 CDN 链接。默认校验 TLS。代理重签证书时可指定 `REQUESTS_CA_BUNDLE`。若需复用此前关闭证书校验的下载方式，可将上方的 `verify_ssl=True` 改为 `verify_ssl=False`。此时仍校验 SHA256，但无法验证服务器身份。准备机与评测机未共享目录时，请复制包含 `nvidia.json` 的整个 Hybrid 目录。

## NVIDIA 纯 Mamba-2 8B，无需训练

本入口只读取 [NVIDIA 原生 56 层模型](https://huggingface.co/nvidia/mamba2-8b-3t-4k/tree/b915550c63ba9359f88f44d1f6a600d85af27302)，使用独立输出目录。其 4K 训练窗口、专用词表和公开权重与下方 Qwen3 迁移版不同。四个长测档都属于外推。跨模型比较请一并报告实际文本、样本数、状态字节和峰值。不同分词器的逐 token PPL 不宜直接比较。

从本分支根目录，在联网准备机执行一次。环境需有现有的 requests、Transformers 4.51.3、tokenizers 和 protobuf。该命令不会安装依赖。下载工具按固定 revision 校验原始 Megatron 单分片（16,474,189,490 B）及 SentencePiece 文件，生成用于离线任务和模型的同一份快速分词器与校验清单。

```bash
python mamba2/fetch_nvidia.py --out mamba2-8b-3t-4k --verify-ssl
python mamba2/fetch_nvidia.py --out mamba2-8b-3t-4k --verify
```

大权重固定切成 16 个 HTTP Range 分片，默认用 4 个进程并行下载到目标目录的子目录。分词器文件走单流。`--workers` 接受 1 至 16，设为 1 时使用单流。若之前直接写入 ModelArts 默认目录，更新代码后用下面的命令续传。若之前指定过 `--out` 或 `NVIDIA_MAMBA_DIR`，请保持同一输出目录。

```bash
python mamba2/fetch_nvidia.py --workers 8 --verify-ssl
```

续传不要加 `--force`。只有从头重下时才加该参数，它会跳过已有文件和 Hub 缓存，并删除原有分片断点。请为分片额外留出一份完整权重的空间，目录总计约 33 GB。分片会先按顺序校验整份权重的 SHA256，再复制至正式路径并复查。请勿同时启动评测或向同一目录重复提交下载作业。

下载固定从 `https://hf-mirror.com` 发起，忽略 `HF_ENDPOINT`，只跟随同站 HTTPS 跳转和镜像返回的 Hugging Face 签名 CDN 链接，包括 `us.aws.cdn.hf.co`。若出现 `Blocked HTTP 308 redirect to huggingface.co`，说明该网络下镜像把请求转回了原站，脚本会停止。可在镜像能提供文件的准备机运行，再复制整个目录。TLS 校验默认开启，代理重签证书时可用 `REQUESTS_CA_BUNDLE` 指向可信 CA 证书包。显式使用 `--no-verify-ssl` 会失去对服务器身份的校验，文件大小和 SHA256 检查仍然执行。

已有文件和 Hub 缓存通过校验后可复用。已有分片时优先续传分片，只有单流断点时继续单流续传。镜像不支持分段时自动回退单流，待单流文件校验通过后再清理已有分片。403 会回到镜像刷新地址，429 按 `Retry-After` 等待，超时、临时服务错误或校验失败最多重试 5 次。分段进度见终端，下载阶段记录在输出目录的 `download.log`。两个原始文件及分词器准备完成后才写 `nvidia.json`。`--verify` 只做离线校验。

把整个 `mamba2-8b-3t-4k` 文件夹放到 ModelArts 的 `/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/nvidia/` 下，或让 `NVIDIA_MAMBA_DIR` 指向包含 `nvidia.json` 的目录。若准备机可直接写上述共享位置，省略 `--out` 即可。原文件需为普通文件，挂载需支持只读 mmap。可用 `python mamba2/fetch_nvidia.py --verify` 在目标机单独检查完整性，评测启动器也会在各节点启动时校验。此流程不读 Qwen 权重，不安装 Megatron 或 mamba-ssm。

从分支根目录在每个节点执行一次。

```bash
bash majob.sh exp/nvidia_3.yaml
```

保留原启动文件名 `nvidia_3.yaml`。附加 `--print-config` 可在无 GPU、无权重时检查计划。正式预设在 torch218 下依次运行 32K、128K、256K、1M 各自支持的全部长测，分别为 19、19、18、17 个入口，合计 73 个。每档的长测 main 与 NIAH 分阶段运行，不启动独立 main。每任务上限 100，SQuAD 至 128K，InfiniteBench 至 256K，缺少必需数据会失败。默认读 `HF_HOME/long_ppl_data/emozilla--pg19-test` 和 `HF_HOME/long_ppl_books_1m/emozilla--pg19`，接受 `LONG_PPL_DATA`、`LONG_PPL_BOOKS` 以及 1M 专用的 `LONG_PPL_DATA_1M`、`LONG_PPL_BOOKS_1M`。按原分词器的实际文档长度选文。从头生成 RULER 数据时保留离线的源文件，避免将 `RULER_DATASET_CACHE_DIR` 指向只有 Qwen 缓存的目录。

结果写入 `/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-mamba2/nvidia-8b-3t-4k/long-4`，与原三档的 `long-3` 目录分开。可用 `NVIDIA_MAMBA_RESULTS` 自定义。单序列 SSD 和卷积缓存共 238,321,664 字节。报告中的 P3 字节仅供参照，不将状态矩阵换算为留存 KV 数量。128K 对应 131,072 个上下文位置和 1,024 个生成位置，P3 参照为 4,731,709,824 字节。

### A800 上的 NVIDIA 8B 融合评测

原命令默认使用 `MAMBA2_TRITON=auto`。在 SM80 上，各 rank 用独立张量对照 PyTorch，检查 513-token 跨窗预填、单步解码和两次 FP32 状态。所有 rank 自检通过并使用同版本 Triton 后，日志会打印 `[NVIDIA Mamba2] triton-… SM80 self-check passed`。如果缺少 Triton、设备不匹配或自检失败，全组使用 PyTorch 并打印原因。可选 `MAMBA2_TRITON=1` 要求通过自检，`MAMBA2_TRITON=0` 使用原路径。选用的后端记录在 `cache_budget.ssd_backend`。真实状态更新中发生错误会停止作业，防止重复推进缓存。

单序列 BF16 评测时，单 token 状态更新和门控分组 RMSNorm 由[官方 Mamba 内核适配](mamba2/SOURCE.md)。64 至 2,048 token 预填沿用原来每 64 个 token 一块、每 8 块汇总一次的 FP32 计算，按组共用 B、C 矩阵。其余长度保留 PyTorch 路径。原生评测默认预填块为 2,048。保留卷积、两处 BF16 舍入和缓存布局，归约与指数计算允许浮点舍入误差。自检相对 L2 阈值为输出 `3e-3`、FP32 状态 `2e-4`。

可选单卡对照无需权重和评测数据。在 torch218 中从分支根目录运行

```bash
python mamba2/bench_triton.py
```

按 NVIDIA 8B 真实头数核验 2,048-token 预填和连续 32 次解码，输出相对 L2 误差、预热后的中位耗时、峰值 allocated 与加速比。范围为单层 SSD、跳连及门控归一化，不含线性层、卷积、词表和数据读取。整场耗时以正式作业为准。

## Qwen3-8B-Base 初始化的 Mamba-2 baseline

每层用 Mamba-2 SSD 读取历史，保留 Qwen3 的词表、嵌入、SwiGLU MLP、块内 RMSNorm、末层 RMSNorm 和输出头。36 层全部替换注意力。评测代码、任务配置和启动器随分支提供；可直接复用 LogKV 的模型目录、ProLong chunks 和离线评测数据。[上游代码版本与许可证](mamba2/SOURCE.md)

| 参数（含词嵌入与独立输出头） | 数量 |
|---|---:|
| Qwen3-8B-Base | 8,190,735,360 |
| 本分支 Mamba-2 | 8,199,164,400 |
| 原样复制自 Qwen | 6,680,776,704 |
| 新初始化的 Mamba-2 参数 | 1,518,387,696 |

模型宽 4096，MLP 中间维 12288。SSD 每层内部宽 3328，有 52 个 64 维 head、2 组输入依赖的 B/C、64 维状态、宽度 4 的因果卷积和门控分组 RMSNorm。Q/K/V、注意力输出投影、Q/K norm 和 RoPE 的语义与 SSD 不同，转换器只迁移共享张量。运行 `cd mamba2 && python prepare.py --count-only` 可重新清点。初始化后可以跑消融；正式对比应评训练后的 checkpoint 并注明适配成本。

对长度 N，完整 prefill 计算量 O(N)，单步 decode 计算量及推理持久状态均为 O(1)。batch=1、bf16 卷积历史和 fp32 SSD 状态时，36 层合计 31,444,992 字节。状态不包括权重、输入、输出和临时激活。SSD 矩阵仅在固定大小的块内构建。使用现有 torch 算子，无需编译或安装 mamba-ssm。公开融合内核的性能需单独测量。

## 准备和训练

下列命令从分支根目录执行。ModelArts 入口沿用 torch218、CUDA 12.8、NCCL 和原离线缓存环境。已备好的 Qwen3-8B-Base 可以是 LitGPT 的 `lit_model.pth` 或 HF safetensors。转换在新目录创建文件并记录随机种子和复制参数数量。

```bash
# 首次初始化（在准备节点执行一次）
bash majob.sh --prepare
# 在 GPU 作业上训练，成功后接完整评测
bash majob.sh --train && bash eval.sh
```

若缺底模，在联网准备节点运行下列命令。下载器固定本次解析到的 revision，按普通文件写入，核对大小及可用的 LFS SHA256。训练和评测本身离线运行。已有本地权重时可跳过下载。

```bash
(cd mamba2 && bash diag.sh fetch_qwen.py --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 --out "${QWEN_BASE:-/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-8B-Base}")
```

CPT 沿用 8B LogKV 的 ProLong 数据路径、32768 上下文、全局 batch 128、micro batch 1、2000 步和初始学习率 5e-6。完整预算为 8,388,608,000 个输入 token，实际完成步数、吞吐和耗时以 checkpoint 元数据和 `training_metrics.jsonl` 为准。训练全模型，使用 Fabric FSDP、activation checkpointing 和分块交叉熵。这是与原实验配平的起始配方，其收敛和长上下文质量有待实测。[训练配置](mamba2/exp/cpt.yaml)

若 ProLong 已按同一 tokenizer 和上下文切好，可直接复用。路径不同时设置 `PROLONG_DATA`。只有原始语料时，先在可写的数据目录准备 chunks。

```bash
export PROLONG_DATA=/home/ma-user/work/bucket-pangu-green/lihourun/longcontext/prolong/data
(cd mamba2 && bash diag.sh data.py --tokenizer_dir "${QWEN_BASE:-/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-8B-Base}" --data_dir "$PROLONG_DATA" --context_length 32768)
```

训练启动器在每个节点启动 torchrun 前试写一条 TensorBoard 标量。启用日志且试写失败时，启动器使用当前 torch218 解释器安装 `tensorboard>=2.14` 并重新试写。离线环境若缺少该依赖，可在 `mamba2/exp/cpt.yaml` 中设置 `enable_tensorboard: false`，训练指标仍会写入 `training_metrics.jsonl`。

## 评测和对照

```bash
# 主线后跑六档长度，默认读取 MAMBA2_CKPT，长文本每任务上限 100 条
set -o pipefail
bash eval.sh | tee mamba2-full.log

# 指定任务做小检查
LIMIT=2 EVAL_LENGTHS=none bash eval.sh exp/eval_full.yaml piqa niah_single_1

# 单独复评 512K 和 1M
EVAL_LENGTHS=512k,1m bash eval.sh

# 预览独立长度阶段的任务、窗口和输出目录
bash majob.sh --plan
```

每个节点执行一次启动器。普通生成、选择题、多轮共享状态、rolling PPL、跨 rank 汇集使用同一版 lm-eval 协议。主线为默认 49 个 main 入口和 20 个 NIAH 入口，后者取 1K–32K 六种长度。之后按下表评测，窗口额外保留 1024 tokens，并剔除主线已测的任务和长度组合。沿用 LogKV 的扩展 RULER 样本协议；Mamba-2 使用相同窗口，其结构不使用 RoPE/YaRN。

| 任务和指标 | 长度 |
|---|---|
| RULER（含 NIAH），按任务及长度报告召回或任务分数 | 32K、64K、128K、256K、512K、1M；SQuAD 至 128K |
| BABILong qa1–qa5、LongBench v2，各自的准确率及分组 | 六档 |
| NIAH 多轮，同一状态连续回答，报告总准确率及 turn1–turn4 | 六档 |
| 长文末段 PPL、bits/byte，长书的多位置 PPL 曲线 | 六档 |
| InfiniteBench 的 10 项任务，各自官方评分 | 32K 至 256K |

默认完整计划与上游一样，在数据缺失时会报告并跳过可选的 PPL、books 或 InfiniteBench。生成最终对比表时，两侧指向相同的 `LONG_PPL_DATA`、`LONG_PPL_BOOKS`、`LONG_PPL_DOCS`、`INFINITEBENCH_DIR` 和 tokenizer。可在完整六档显式设置 `EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2,infinitebench`，并先运行下方数据检查。单独选超长档按上游默认运行 RULER、BABILong、books、LongBench v2，其他长文本套件可显式选择。LongBench v2 缺数据会报错。[六档评测配置](mamba2/exp/eval_full.yaml) · [上游 512K/1M 协议](mamba2/docs/eval-512k-1m.md)

在联网节点补齐长文本数据时，使用分支内的原下载工具。下例使用已有的评测长文和书籍，可用 `--ppl-hub` / `--ppl-books-hub` 指定与对照一致的来源。默认采用平台的无证书校验方式，环境变量由 `diag.sh` 设置。主线常识及 LongBench v1 等任务继续复用 torch218 的原离线缓存。

```bash
(cd mamba2 && bash diag.sh unused/fetch_long_eval_data.py \
  --lengths 32k,64k,128k,256k,512k,1m --longbench2 --infinitebench --ruler-essays --ruler-cwe \
  --ppl-data "$LONG_PPL_DATA" --ppl-books-data "$LONG_PPL_BOOKS" --tokenizer "${QWEN_BASE:-/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-8B-Base}")
(cd mamba2 && bash diag.sh unused/check_long_eval_data.py \
  --lengths 32k,64k,128k,256k,512k,1m --tokenizer "${QWEN_BASE:-/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-8B-Base}")
```

结果写入 `MAMBA2_RESULTS` 或配置中的独立目录，按长度分子目录。JSON 记录样本、精确依赖版本、模型配置、参数量、TTFT、prefill/decode/forward 吞吐和 CUDA allocated/reserved 峰值。SSD 和卷积状态按实际分配计入 `cache_budget.persistent_cache_bytes`。KV 槽位压缩率记为 `null`；内存对照可使用双方的持久字节和 CUDA 峰值。固定 `LOGKV_EVAL_PREFILL_CHUNK` 与 `LOGKV_EVAL_MLP_CHUNK` 并记录实际设置，便于解释速度差异；Mamba-2 的外层 prefill 分块默认 2048。[参考指标口径](mamba2/docs/evaluation-metrics.md)

```bash
# 对同一阶段的两份完整结果核对样本、prompt、target 和生成参数
python mamba2/compare_inputs.py "$LOGKV_STAGE_JSON" "$MAMBA2_STAGE_JSON"

# 从两侧实际日志汇总主线和六档长文本表
python mamba2/unused/parse_lmeval_table.py \
  --log LogKV logkv-full.log --log Mamba2 mamba2-full.log > comparison.csv
```

汇总表沿用上游的 `AVG_all` 和分档列。部分运行会留空，分组均值只平均已有值，比较时需核对两侧的任务与样本覆盖。分档 RULER、BABILong、PPL、逐轮与 InfiniteBench 可单独比较。

## 验证范围

在 CPU PyTorch 2.11.0、Transformers 4.51.3、lm-eval 0.4.11、datasets 4.8.4 下验证了 SSD 的前向和梯度、跨块状态与重置、单步优化、两种权重格式和四类评测请求；单组 mixer 与 Transformers 4.51.3 的 Mamba2Mixer 比对。启动器的 14 个阶段经 dry run 与固定版本的 LogKV 8B 完整评测逐项核对了任务、顺序、窗口和样本上限。

端到端使用真实 Qwen tokenizer、小型随机模型和正式 `niah_single_1`，在 32K、1M 各跑一条。实际 prompt 长度分别为 32,478 和 1,047,945，均无截断，每条生成 128 tokens，完成 JSON、CSV 和 XLSX 导出。本次没有目标 CUDA 机器、8B CPT 产物和完整共享语料，8B 模型的训练质量、GPU 性能及全套任务分数待测。复现本地回归可运行 `python -m pytest -q`。
