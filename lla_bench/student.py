"""Qwen3 backbone transfer and standalone HAttention checkpoint export."""
import hashlib
import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import save_torch_state_dict

from .model import HAttentionLM, HConfig, Mixer


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def base_identity(folder):
    _, files = _teacher_files(folder)
    files += ["config.json", "tokenizer.json", "tokenizer_config.json"]
    return {name: file_hash(folder / name) for name in files}


def _unique_index(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in Qwen3 tensor index")
    return result


def _teacher_files(folder):
    index = folder / "model.safetensors.index.json"
    if not index.exists():
        return None, ["model.safetensors"]
    mapping = json.loads(index.read_text(), object_pairs_hook=_unique_index)["weight_map"]
    if not mapping or any(not name or Path(name).name != name for name in mapping.values()):
        raise ValueError("invalid Qwen3 shard name or empty tensor index")
    return mapping, sorted(set(mapping.values()))


def _teacher_on_device(folder, device):
    from safetensors import safe_open
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.integrations.accelerate import init_empty_weights
    from transformers.modeling_utils import no_init_weights

    cfg = Qwen3Config.from_pretrained(folder, local_files_only=True, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa")
    if getattr(cfg, "quantization_config", None) is not None:
        raise ValueError("V2 requires an unquantized Qwen3 teacher")
    # Keep non-persistent RoPE buffers initialized on CPU, as in from_pretrained.
    with no_init_weights(), init_empty_weights():
        model = Qwen3ForCausalLM(cfg)
    mapping, shards = _teacher_files(folder)
    state = {}
    for shard in shards:
        with safe_open(folder / shard, framework="pt") as tensors:
            if mapping is not None and set(tensors.keys()) != {k for k, v in mapping.items() if v == shard}:
                raise ValueError(f"inconsistent tensor index for {shard}")
            for name in tensors.keys():
                tensor = tensors.get_tensor(name)
                if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    raise ValueError(f"unsupported Qwen3 teacher dtype {tensor.dtype} for {name}")
                state[name] = tensor.to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def load_teacher(folder, *, device=None):
    from transformers import Qwen3ForCausalLM

    if device is not None:
        return _teacher_on_device(Path(folder), device).eval().requires_grad_(False)

    model, info = Qwen3ForCausalLM.from_pretrained(
        folder, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"incomplete Qwen3 teacher: {info}")
    return model.eval().requires_grad_(False)


@torch.no_grad()
def _initialize_v2(mixer, attn, dt):
    """Initialize the grouped HAttention projections from the corresponding Qwen GQA layer."""
    cfg = mixer.cfg
    h, d, g = cfg.num_heads, cfg.head_dim, cfg.n_groups
    gate, x, key, query, time, levels = mixer.in_proj.weight.split(
        [h*d, h*d, g*d, g*d, h, h*cfg.trained_levels], dim=0)
    q = attn.q_proj.weight.float()
    v = attn.v_proj.weight.float()
    # Unit-RMS inputs give a per-channel scale equal to the projection row norm.
    gate.copy_(torch.nn.functional.normalize(q, dim=1))
    x.copy_(v.view(g, d, -1).repeat_interleave(h // g, dim=0).flatten(0, 1))
    # The grouped queries cannot retain all independent Qwen heads. Share their mean,
    # scale Q and K for dot products and compensate for the slope of SiLU near zero.
    folded = q.view(g, h // g, d, -1).mean(1).flatten(0, 1)
    scale = 2 * d ** -0.25
    query.copy_(torch.nn.functional.normalize(folded, dim=1) * scale)
    key.copy_(torch.nn.functional.normalize(attn.k_proj.weight.float(), dim=1) * scale)
    mixer.conv1d.weight.zero_()
    mixer.conv1d.weight[..., -1] = 1
    mixer.conv1d.bias.zero_()
    # Restore the projected value scale after the gated RMSNorm.
    mixer.out_proj.weight.copy_(attn.o_proj.weight.float() * (v.norm() / math.sqrt(g*d)))
    levels.mul_(0.1)
    time.zero_()
    # One head per four covers longer e-fold times. Split its decay rate between
    # A and dt, as shrinking dt alone would suppress writes to memory.
    tau = torch.logspace(math.log10(min(32, cfg.block_size)), math.log10(cfg.block_size),
                         dt[::4].numel(), device=dt.device)
    dt[::4] = tau.rsqrt()
    mixer.A_log[::4] = -0.5 * tau.log()


def student_config(c, context, *, v2=False):
    if (c.model_type != "qwen3" or c.hidden_act != "silu" or c.tie_word_embeddings
            or c.num_attention_heads * c.head_dim != c.hidden_size):
        raise ValueError("expected a dense, untied Qwen3 Base with matching head and hidden dimensions")
    return HConfig(c.hidden_size, c.num_attention_heads, c.num_hidden_layers, c.vocab_size,
                  c.num_key_value_heads, c.head_dim, c.head_dim, 1, 4, c.rms_norm_eps, False, True,
                  trained_levels=(context - 1).bit_length() + 1, block_size=context,
                  student=True, mlp_width=c.intermediate_size, v2=v2)


def convert(teacher, context, *, v2=False, borrow_frozen=False):
    # During alignment only the mixers train. The untouched BF16 tensors can
    # share storage until each student FSDP unit materializes its FP32 masters.
    if borrow_frozen and (not v2 or any(p.requires_grad for p in teacher.parameters())):
        raise ValueError("borrowing requires a frozen teacher and the V2 training wrapper")
    cfg = student_config(teacher.config, context, v2=v2)
    with torch.device("meta"):
        student = HAttentionLM(cfg)

    def transfer(dest, origin):
        state = origin.state_dict()
        if v2:
            state = {k: v if borrow_frozen and v.dtype == torch.bfloat16 else v.clone()
                     for k, v in state.items()}
        dest.load_state_dict(state, assign=True)

    transfer(student.backbone.embeddings, teacher.model.embed_tokens)
    transfer(student.backbone.norm_f, teacher.model.norm)
    transfer(student.lm_head, teacher.lm_head)
    for block, source in zip(student.backbone.layers, teacher.model.layers, strict=True):
        with torch.no_grad(), torch.device(source.self_attn.q_proj.weight.device if v2 else "cpu"):
            block.mixer = Mixer(cfg)
            dt = torch.empty(cfg.num_heads).uniform_(-6.9, -2.3).exp()
            if v2:
                _initialize_v2(block.mixer, source.self_attn, dt)
                for child in block.mixer.children():
                    child.to(dtype=teacher.dtype)
            else:
                block.mixer.out_proj.weight.zero_()
            block.mixer.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            if not v2:
                block.mixer.to(dtype=teacher.dtype)
        for dest, origin in ((block.mixer_norm, source.input_layernorm),
                             (block.mlp_norm, source.post_attention_layernorm), (block.mlp, source.mlp)):
            transfer(dest, origin)
    return student


def checkpoint_report(folder, *, verify_all=False):
    report = json.loads((folder / "training.json").read_text())
    files = report["files_sha256"]
    if verify_all:
        index = folder / "model.safetensors.index.json"
        required = {"config.json", "tokenizer.json", "tokenizer_config.json"}
        if index.exists():
            required.add(index.name)
            required.update(json.loads(index.read_text())["weight_map"].values())
        else:
            required.add("model.safetensors")
        if not required.issubset(files) or set(files) != set(report["file_stats"]):
            raise ValueError(f"incomplete checkpoint manifest: {folder}")
    for name, digest in files.items():
        if Path(name).name != name:
            raise ValueError(f"invalid checkpoint asset name: {name}")
        path = folder / name
        st = path.stat()
        if (verify_all or [st.st_size, st.st_mtime_ns] != report["file_stats"][name]) and file_hash(path) != digest:
            raise ValueError(f"checkpoint asset changed since export: {path}")
    return report


def _stream_weights(folder, cfg, model, primary):
    """Visit one FSDP unit at a time. Only rank zero retains one output shard on CPU."""
    from contextlib import nullcontext
    from itertools import groupby

    from huggingface_hub import split_torch_state_dict_into_shards
    from safetensors.torch import save_file
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    # Initialize the root before summoning a separately wrapped embedding.
    if isinstance(model, FSDP) and not model.check_is_root():
        raise ValueError("V2 export expects the complete FSDP root")
    with torch.device("meta"):
        layout = {k: v.to(cfg.checkpoint_dtype(k, torch.bfloat16))
                  for k, v in HAttentionLM(cfg).state_dict().items()}
    if len(layout) != sum(1 for _ in model.parameters()):
        raise ValueError("unexpected V2 model parameters during export")
    plan = split_torch_state_dict_into_shards(layout, max_shard_size="2GB")

    def owner(name):
        unit = module = model
        for part in name.split(".")[:-1]:
            module = getattr(module, part)
            if isinstance(module, FSDP):
                unit = module
        return unit

    shard = {}
    for unit, names in groupby(layout, key=owner):
        ctx = (FSDP.summon_full_params(unit, recurse=False, writeback=False, rank0_only=True)
               if isinstance(unit, FSDP) else nullcontext())
        with ctx:
            if not primary:
                continue
            for name in names:
                param = model.get_parameter(name)
                if param.shape != layout[name].shape:
                    raise ValueError(f"incomplete export parameter: {name}")
                shard[name] = param.detach().to(device="cpu", dtype=layout[name].dtype, copy=True)
                filename = plan.tensor_to_filename[name]
                keys = plan.filename_to_tensors[filename]
                if name == keys[-1]:
                    if list(shard) != keys:
                        raise ValueError(f"non-contiguous export shard: {filename}")
                    save_file(shard, folder / filename, metadata={"format": "pt"})
                    shard.clear()
    if primary and plan.is_sharded:
        index = dict(metadata=plan.metadata, weight_map=plan.tensor_to_filename)
        (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def export_checkpoint(out, cfg, state, tokenizer_dir, report, *, retry_incomplete=False):
    streaming = isinstance(state, torch.nn.Module)
    primary = not streaming or not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    if primary:
        if (out / "training.json").exists():
            raise FileExistsError(out)
        out.mkdir(parents=True, exist_ok=retry_incomplete)
    folder = out
    if streaming:
        _stream_weights(folder, cfg, state, primary)
        if not primary:
            return
    else:
        save_torch_state_dict({k: v.detach().to(device="cpu", dtype=cfg.checkpoint_dtype(k, torch.bfloat16))
                               for k, v in state.items()}, folder, max_shard_size="2GB")
    saved = asdict(cfg)
    if not cfg.v2:
        del saved["v2"]
    (folder / "config.json").write_text(json.dumps(dict(model_type="qwen3_hattention", **saved), indent=2))
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "special_tokens_map.json",
                 "vocab.json", "merges.txt", "added_tokens.json", "tokenizer.model"):
        source = tokenizer_dir / name
        if source.exists():
            shutil.copyfile(source, folder / name)
    if not all((folder / f).is_file() for f in ("tokenizer.json", "tokenizer_config.json")):
        raise FileNotFoundError(f"incomplete Qwen tokenizer in {tokenizer_dir}")
    report = {**report, "files_sha256": {p.name: file_hash(p) for p in sorted(folder.iterdir())}}
    report["file_stats"] = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in folder.iterdir()}
    (folder / "training.json").write_text(json.dumps(report, indent=2))
    print(f"[checkpoint] saved stage={report.get('stage')} steps={report.get('actual_steps', 0)} "
          f"path={out.resolve()}", flush=True)
