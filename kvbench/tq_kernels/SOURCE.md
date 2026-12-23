# TurboQuant 4-bit NC 算子来源

[Apache-2.0 许可证](LICENSE) 适用于本目录移植的 vLLM 算子。固定 [vLLM v0.24.0](https://github.com/vllm-project/vllm/tree/ee0da84ab9e04ac7610e28580af62c365e898389)，commit 为 `ee0da84ab9e04ac7610e28580af62c365e898389`。

| 本地内容 | 上游 |
| --- | --- |
| `_kernels.py` 的量化、打包和写入 | [triton_turboquant_store.py](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/v1/attention/ops/triton_turboquant_store.py) |
| `_kernels.py` 的按 KV 分段解码和解包 | [triton_turboquant_decode.py](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/v1/attention/ops/triton_turboquant_decode.py) |
| `_stage2.py` 的跨分段归约 | [triton_decode_attention.py](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/v1/attention/ops/triton_decode_attention.py#L575-L639) |
| `unpack` 的精度和逆旋转顺序 | [turboquant_attn.py](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/v1/attention/backends/turboquant_attn.py#L763-L853) |
| 上级目录的 `centroids.py` | [centroids.py](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/model_executor/layers/quantization/turboquant/centroids.py) |

本地直接导入 Triton 和 PyTorch，移除 vLLM 引擎、FP8、3-bit 以及多余的跨字节读取。仅支持 Qwen3-8B 的 128 维布局。每个 KV 头每位置共 134 字节，依次为 64 字节键索引、FP16 范数、64 字节值索引、FP16 缩放和最小值。NC 在解码及解包时将质心向量重新归一化。长续写先按原版解为 FP16，再对 K 作 FP16 逆旋转，最后返回 BF16。

按 16 个位置一页连续分配，槽位、页号和长度由调用端从同一份连续索引中取出。16,384 位置一块处理写入与整段解包。1,049,600 位置、8 个 KV 头下，每个量化层的缓存为 1,125,171,200 字节。缓存地址乘法使用 int64。解包输出单张 BF16 K 或 V 超过 2 GiB，每次内核只索引一个分块的 FP16 工作区。解包输出预留尾部空间以就地追加当前块。调用方仍需预留完整解包输出空间。

本地用 Triton 3.7 CPU 解释器检查打包、解包和 GQA 解码，另将四个内核离线编译至 SM80 PTX。尚未在 A800 运行，也未实测 ModelArts 的 Triton 3.6.0。
