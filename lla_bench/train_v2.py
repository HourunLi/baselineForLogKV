"""Qwen3-8B -> Log-Linear V2. Layer alignment, end-to-end KD, then long CPT."""
import argparse
import gc
import hashlib
import json
import math
import os
import resource
import sys
import time
from contextlib import contextmanager
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.distributed.elastic.multiprocessing.errors import record
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy

from . import budget, prolong, v2_checkpoint, v2_data
from .model import HAttentionLM, Mixer
from .pipeline import check_shared_root
from .student import base_identity, convert, export_checkpoint, file_hash, load_teacher, student_config
from .train_student import distill_backward, runtime_report


PROCESS_GROUP_TIMEOUT = timedelta(hours=2)
SMOKE_STEPS = 3


def _peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def _log_preflight(rank, stage, status, started):
    if int(os.getenv("LOCAL_RANK", 0)) != 0:
        return
    memory = [f"peak_rss_bytes={_peak_rss_bytes()}"]
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                memory.append(f"rss_bytes={int(line.split()[1]) * 1024}")
                break
    except OSError:
        pass
    for name in ("memory.current", "memory.max", "memory.events"):
        try:
            value = (Path("/sys/fs/cgroup") / name).read_text().strip()
        except OSError:
            continue
        if name == "memory.events":
            memory.extend(line.replace(" ", "=") for line in value.splitlines() if line.startswith("oom_kill "))
        else:
            memory.append(f"{name}={value}")
    print(f"[preflight] rank={rank} {stage} {status} seconds={time.monotonic()-started:.1f} "
          + " ".join(memory), flush=True)


@contextmanager
def _preflight_step(stage, group):
    # All ranks report local failures before any worker enters the next collective.
    rank = dist.get_rank() if dist.is_initialized() else 0
    started = time.monotonic()
    log = stage in ("ProLong", "teacher_hash", "identity", "GPU", "load_teacher")
    if log:
        _log_preflight(rank, stage, "start", started)
    error = None
    try:
        yield
    except (Exception, SystemExit) as exc:
        if not dist.is_initialized():
            raise
        error = f"rank={rank} {type(exc).__name__}: {exc}"
    if dist.is_initialized():
        errors = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, error, group=group)
        if any(errors):
            _log_preflight(rank, stage, "failed", started)
            raise RuntimeError(f"{stage} failed: " + " | ".join(filter(None, errors)))
    if log:
        _log_preflight(rank, stage, "done", started)


def primary_value(value, group):
    if dist.is_initialized():
        obj = [value]
        dist.broadcast_object_list(obj, src=0, group=group)
        return obj[0]
    return value


def summed(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def planned_world_size():
    local = os.getenv("GPUS_PER_NODE") or os.getenv("MA_NUM_GPUS")
    if local or os.getenv("MA_NUM_HOSTS"):
        return int(local or torch.cuda.device_count()) * int(os.getenv("MA_NUM_HOSTS", "1"))
    return int(os.getenv("WORLD_SIZE") or torch.cuda.device_count() or 1)


def preflight(config, base, cache, world, rank, *, formal, group=None):
    with _preflight_step("ProLong", group):
        if formal:
            budget.verify_v2_recipe(config)
            qwen = json.loads((base / "config.json").read_text())
            expected = dict(model_type="qwen3", rms_norm_eps=1e-6, num_hidden_layers=36, hidden_size=4096, intermediate_size=12288,
                            num_attention_heads=32, num_key_value_heads=8, head_dim=128, vocab_size=151936)
            if (not expected.items() <= qwen.items() or qwen.get("quantization_config") is not None
                    or qwen["max_position_embeddings"] < config["context_length"]):
                raise ValueError(f"Expected original Qwen3-8B-Base config at {base}")
        if world < 1 or config["validation_blocks"] % world or any(
                s["global_batch_size"] % world for s in config["stages"].values()):
            raise ValueError(f"world size {world} must divide each global batch and the validation split")
        leader = int(os.getenv("LOCAL_RANK", 0)) == 0 or rank == 0
        local = v2_data.inspect_cache(cache, config) if leader else None
    plan = primary_value(local, group)
    with _preflight_step("teacher_hash", group):
        if leader and local != plan:
            raise ValueError("inconsistent ProLong cache across nodes")
        if rank == 0:
            print(f"[ProLong] world={world} {cache} {json.dumps(plan)}", flush=True)
        local_hashes = base_identity(base) if leader else None
    hashes = primary_value(local_hashes, group)
    with _preflight_step("runtime", group):
        if leader and hashes != local_hashes:
            raise ValueError("Qwen3 teacher weights or tokenizer differ across nodes")
        runtime = runtime_report()
        runtime["versions"]["numpy"] = version("numpy")
        for source in ("train_v2.py", "v2_data.py", "v2_checkpoint.py", "v2_loss.py", "litgpt/chunked_loss.py",
                       "triton_runtime.py", "triton_local.py", "triton_scan.py", "triton_decode.py"):
            runtime["source_sha256"][source] = file_hash(Path(__file__).parent / source)
        identity = dict(recipe=config, world_size=world, teacher_sha256=hashes, index_sha256=plan["index_sha256"],
                        selection_sha256=plan["selection_sha256"], source_sha256=runtime["source_sha256"],
                        versions=runtime["versions"])
    with _preflight_step("identity", group):
        settings = identity, os.getenv("LLA_TRITON", "auto")
        if primary_value(settings, group) != settings:
            raise ValueError("V2 training code, recipe or environment differs across ranks")
    return plan, identity, runtime


def shard_groups(group, *, smoke=False, require_hybrid=False, timeout=PROCESS_GROUP_TIMEOUT):
    world, rank = (dist.get_world_size(), dist.get_rank()) if dist.is_initialized() else (1, 0)
    with _preflight_step("FSDP topology", group):
        local = os.getenv("LOCAL_WORLD_SIZE")
        settings = smoke, local
        if primary_value(settings, group) != settings:
            raise ValueError("smoke mode or LOCAL_WORLD_SIZE differs across ranks")
        # CPU tests also launch process groups directly without torchrun.
        if local is None and not require_hybrid and "RANK" not in os.environ:
            return None
        if not local:
            raise ValueError("LOCAL_WORLD_SIZE required for torchrun")
        width = int(local)
        if width < 1 or world % width or (width == 1 and world > 1) or (require_hybrid and width == world):
            raise ValueError(f"invalid FSDP topology: world={world} LOCAL_WORLD_SIZE={width}")
        if "GROUP_RANK" in os.environ and int(os.environ["GROUP_RANK"]) != rank // width:
            raise ValueError(f"GROUP_RANK inconsistent with rank={rank} LOCAL_WORLD_SIZE={width}")
        if int(os.environ["LOCAL_RANK"]) != rank % width:
            raise ValueError(f"LOCAL_RANK inconsistent with rank={rank} LOCAL_WORLD_SIZE={width}")
    if width == world:
        return None
    rows = [list(range(i, i + width)) for i in range(0, world, width)]
    cols = [list(range(i, world, width)) for i in range(width)]
    shard, _ = dist.new_subgroups_by_enumeration(rows, timeout=timeout)
    replica, _ = dist.new_subgroups_by_enumeration(cols, timeout=timeout)
    return shard, replica


def wrap(module, device, world, groups=None):
    module.float().requires_grad_(True)
    if world == 1:
        return module
    strategy = ShardingStrategy.HYBRID_SHARD if groups else ShardingStrategy.FULL_SHARD
    return FSDP(module, device_id=device, use_orig_params=True, limit_all_gathers=True,
                sharding_strategy=strategy, process_group=groups)


def wrap_student(student, device, world, groups=None):
    # Alignment mixers were independent FSDP roots. Re-materialize one at a time
    # before wrapping full decoder blocks for end-to-end training.
    restoring = student.lm_head.weight.is_meta
    if restoring:
        # A full stage snapshot will populate every parameter before its first use.
        for module in (student.backbone.embeddings, student.backbone.norm_f, student.lm_head):
            module.to_empty(device=device)
    for i, layer in enumerate(student.backbone.layers):
        if restoring:
            layer.to_empty(device=device)
        if isinstance(layer.mixer, FSDP):
            with FSDP.summon_full_params(layer.mixer, writeback=False):
                with torch.device("meta"):
                    mixer = Mixer(student.config)
                mixer.load_state_dict({k: v.detach().clone() for k, v in layer.mixer.module.state_dict().items()},
                                      assign=True)
            layer.mixer = mixer
        student.backbone.layers[i] = wrap(layer, device, world, groups)
    # Keep the two vocabulary matrices out of the long-lived root flat parameter.
    # The head can release its full gradient before the first block is recomputed.
    student.backbone.embeddings = wrap(student.backbone.embeddings, device, world, groups)
    student.lm_head = wrap(student.lm_head, device, world, groups)
    return wrap(student, device, world, groups)


def build_optimizer(model, config, alignment, device):
    groups = {}
    for name, param in model.named_parameters():
        dynamics = name.endswith((".A_log", ".dt_bias", ".D", ".L"))
        rate = "dynamics_lr" if dynamics else ("mixer_lr" if alignment or ".mixer." in name else "lr")
        decay = 0.0 if dynamics or "norm" in name or name.endswith(".bias") else config["weight_decay"]
        groups.setdefault((rate, decay), []).append(param)
    return torch.optim.AdamW([dict(params=params, lr=config[rate], base_lr=config[rate], weight_decay=decay)
                              for (rate, decay), params in groups.items()], fused=device.type == "cuda")


def update(model, optimizer, config, spec, step, total, replicas=1):
    warmup = spec["warmup_steps"]
    if step <= warmup:
        factor = step / warmup
    else:
        p = (step - warmup) / (spec["steps"] - warmup)
        factor = 1 - (1 - config["min_lr_ratio"]) * (1 - math.cos(math.pi * p)) * 0.5
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * factor
    # All parameters are sharded, including independent alignment roots.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    # One collective and host synchronization for the loss and global norm.
    squared = torch.stack(torch._foreach_norm(grads)).square().sum()
    stats = summed(torch.stack((total, squared)))
    if replicas > 1:
        # Gradient shards repeat across nodes. Loss covers distinct examples.
        stats[1].div_(replicas)
    stats[1].sqrt_()
    global_loss, norm = stats.tolist()
    if not math.isfinite(global_loss) or not math.isfinite(norm):
        raise FloatingPointError(f"nonfinite loss or gradient norm at step {step}")
    if norm > config["grad_clip"] - 1e-6:
        torch._foreach_mul_(grads, (config["grad_clip"] / (stats[1] + 1e-6)).clamp(max=1))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return global_loss / spec["global_batch_size"], norm


def microstep(name, spec, model, teacher, batch, accumulation):
    ids, labels = batch[:, :-1], batch[:, 1:]
    with torch.autocast(batch.device.type, enabled=batch.is_cuda, dtype=torch.bfloat16, cache_enabled=False):
        if name.startswith("align"):
            return distill_backward(teacher.model, model, ids, accumulation)
        kwargs = {}
        if name == "kd" and accumulation:
            with torch.no_grad():
                hidden = teacher.model(input_ids=ids, use_cache=False).last_hidden_state
            kwargs = dict(teacher_hidden=hidden, teacher_head=teacher.lm_head.weight,
                          alpha=spec["alpha"], temperature=spec["temperature"])
        loss = model(ids, targets=labels, **kwargs)
    if accumulation:
        (loss / accumulation).backward()
    return loss.detach()


@torch.no_grad()
def validate(name, spec, model, teacher, config, cache, rank, world, device):
    model.eval()
    losses = []
    for batch in v2_data.batches(cache, config, "validation", rank, world):
        losses.append(microstep(name, spec, model, teacher, batch[:, :spec["window"] + 1].to(device), None))
    result = (summed(torch.stack(losses).mean(0)) / world).cpu()
    if not torch.isfinite(result).all():
        raise FloatingPointError(f"nonfinite validation loss during {name}")
    if name.startswith("align"):
        return dict(relative_mse=result.mean().item(), per_layer_relative_mse=result.tolist())
    return dict(ce=result.item(), ppl=math.exp(result.item()))


def resources(device):
    # ru_maxrss is a process lifetime high-water mark. CUDA stats reset per stage.
    host = _peak_rss_bytes()
    values = {"max_rank_peak_rss_bytes": host}
    if device.type == "cuda":
        values.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    if dist.is_initialized():
        peaks = torch.tensor(list(values.values()), dtype=torch.long, device=device)
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        values = dict(zip(values, peaks.tolist()))
    values["local_peak_rss_bytes"] = host
    return values


def memory_line(peaks):
    return " ".join(f"{k.removesuffix('_bytes')}={v / 2**30:.2f}GiB" for k, v in peaks.items())


def train_stage(root, config, cache, model, teacher, name, device, rank, world, identity,
                records, generation, folder, progress, *, groups=None, smoke=False, group=None):
    spec = config["stages"][name]
    size, window, steps = spec["global_batch_size"], spec["window"], spec["steps"]
    accumulation = size // world
    optimizer = build_optimizer(model, config, name.startswith("align"), device)
    checkpoint_args = dict(shard_group=groups[0]) if groups else {}
    replicas = dist.get_world_size(groups[1]) if groups else 1
    start, elapsed = 0, 0.0
    if progress is not None:
        start, elapsed = progress["step"], progress["seconds"]
        v2_checkpoint.restore(folder, model, None if start == steps else optimizer, **checkpoint_args)
        if rank == 0:
            print(f"[resume] {name} step={start}/{steps} from {folder}", flush=True)
        if start == steps:
            return generation
    model.train()
    if smoke:
        from . import v2_smoke
        rows = []
    batches = v2_data.batches(cache, config, name, rank, world, start_step=start)
    t0 = time.monotonic()
    stop = SMOKE_STEPS if smoke else steps
    for step in range(start + 1, stop + 1):
        if smoke:
            started = v2_smoke.start(device, group, step)
        total = torch.zeros((), device=device)
        for _ in range(accumulation):
            batch = next(batches)
            if batch.shape != (1, window + 1):
                raise ValueError(f"bad {name} sample: {batch.shape}")
            total += microstep(name, spec, model, teacher, batch.to(device), accumulation)
        loss, norm = update(model, optimizer, config, spec, step, total, replicas)
        if smoke:
            v2_smoke.finish(started, device, group, name, spec, loss, norm, step, rows)
            continue
        if step == start + 1 or step % 10 == 0 or step == steps:
            peaks = resources(device)
            if rank == 0:
                seconds = time.monotonic() - t0
                speed = (step - start) * size * window / seconds
                print(f"[{name}] {step}/{steps} loss={loss:.6f} grad={norm:.5g} "
                      f"tokens={step * size * window} seconds={elapsed + seconds:.1f} "
                      f"global_tok_s={speed:.1f} {memory_line(peaks)}", flush=True)
        if step == steps:
            metrics = validate(name, spec, model, teacher, config, cache, rank, world, device)
            seconds = elapsed + time.monotonic() - t0
            records[name] = dict(steps=steps, global_batch_size=size, sequence_length=window,
                                 input_tokens=steps * size * window, last_loss=loss, validation=metrics,
                                 seconds=seconds, gpu_hours=seconds * world / 3600 if device.type == "cuda" else 0)
            records[name].update(resources(device))
            if rank == 0:
                print(f"[validation] {name} {json.dumps(records[name])}", flush=True)
        if step == steps or step % config["save_interval"] == 0:
            generation += 1
            saved_at = time.monotonic()
            v2_checkpoint.save(root, generation, model, optimizer, dict(identity=identity, step=step, stage=name,
                               seconds=elapsed + saved_at - t0, training_stages=records), **checkpoint_args)
            peaks = resources(device)
            if rank == 0:
                print(f"[saved] {name} step={step} seconds={time.monotonic()-saved_at:.1f} "
                      f"{memory_line(peaks)}", flush=True)
    return generation


def run(config, base, cache, root, device, *, formal=True, group=None, smoke=False):
    world, rank = (dist.get_world_size(), dist.get_rank()) if dist.is_initialized() else (1, 0)
    plan, identity, runtime = preflight(config, base, cache, world, rank, formal=formal, group=group)
    groups = shard_groups(group, smoke=smoke)
    width = dist.get_world_size(groups[0]) if groups else world
    topology = dict(strategy="HYBRID_SHARD" if groups else "FULL_SHARD", shard_size=width, replica_size=world // width)
    identity["fsdp"] = runtime["fsdp"] = topology
    runtime["nccl"] = {key: os.getenv(key) for key in ("NCCL_IB_DISABLE", "NCCL_NET", "NCCL_NET_PLUGIN")}
    if groups:
        print(f"[FSDP] rank={rank} HYBRID_SHARD shard={dist.get_process_group_ranks(groups[0])} "
              f"replicate={dist.get_process_group_ranks(groups[1])}", flush=True)
    if rank == 0:
        print(f"[V2] smoke={smoke} fsdp={topology} nccl={runtime['nccl']}", flush=True)
    if smoke:
        for name, spec in config["stages"].items():
            if spec["steps"] < SMOKE_STEPS:
                raise ValueError(f"smoke requires at least {SMOKE_STEPS} steps in {name}")
        generation, folder, progress = 0, None, None
    else:
        if world > 1:
            with _preflight_step("shared_root", group):
                check_shared_root(root, rank, world, group=group)
        with _preflight_step("latest", group):
            latest = v2_checkpoint.latest(root, identity) if rank == 0 else None
        generation, folder, progress = primary_value(latest, group)
        with _preflight_step("output", group):
            output, marker = root / "cpt", root / "EXPORTING"
            snapshot_id = progress["identity"] if progress and "cpt" in progress["training_stages"] else identity
            stamp = hashlib.sha256(json.dumps(snapshot_id, sort_keys=True).encode()).hexdigest()
            retry = (progress is not None and "cpt" in progress["training_stages"] and marker.is_file()
                     and marker.read_text() == f"{stamp}:{generation}" and not (output / "training.json").exists())
            if output.exists() and not retry:
                raise FileExistsError(f"V2 output exists, refusing to overwrite: {output}")
            if progress:
                runtime["resume"] = dict(stage=progress["stage"], step=progress["step"], generation=generation,
                                         source_sha256=progress["identity"]["source_sha256"])
    records = progress["training_stages"] if progress else {}
    names = list(config["stages"])
    start = names.index(progress["stage"]) if progress else 0
    if device.type == "cuda":
        with _preflight_step("GPU", group):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("V2 requires BF16 CUDA workers")
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            # Within one shard group, FP32 parameters, gradients and Adam moments
            # must fit before accounting for activations and temporary all-gathers.
            if formal and 8_876_197_248 * 16 >= total_bytes * width:
                raise ValueError("Insufficient GPU memory per shard group for V2 FP32 AdamW states and gradients")
            runtime["gpu"] = torch.cuda.get_device_name(device)
        from .triton_runtime import prepare
        with _preflight_step("attention", group):
            runtime["attention_backend"] = prepare(device, group=group)
    torch.manual_seed(config["seed"])
    teacher = None
    if "kd" not in records:
        with _preflight_step("load_teacher", group):
            teacher = load_teacher(base, device=device) if device.type == "cuda" else load_teacher(base).float()
    if names[start].startswith("align"):
        student = convert(teacher, config["context_length"], v2=True, borrow_frozen=True).requires_grad_(False)
    else:
        # KD and CPT snapshots already contain the entire student. For CPT
        # resumes the teacher is verified once per node but never loaded.
        from transformers import Qwen3Config
        source = Qwen3Config.from_pretrained(base, local_files_only=True)
        with torch.device("meta"):
            student = HAttentionLM(student_config(source, config["context_length"], v2=True))
    cfg = student.config
    model = None
    if names[start].startswith("align"):
        for layer in student.backbone.layers:
            layer.mixer = wrap(layer.mixer, device, world, groups)
        model = torch.nn.ModuleList([layer.mixer for layer in student.backbone.layers])
    for name in names[start:]:
        if smoke and rank == 0:
            print(f"[smoke] starting {name} window={config['stages'][name]['window']}", flush=True)
        include_rewrap = smoke and name == "kd"
        if include_rewrap and device.type == "cuda":
            # Include the alignment-to-KD rewrap in the smoke stage peak.
            torch.cuda.reset_peak_memory_stats(device)
        if name == "cpt":
            teacher = None
        if not name.startswith("align") and (model is None or isinstance(model, torch.nn.ModuleList)):
            model = None
            model = wrap_student(student, device, world, groups)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            if not include_rewrap:
                torch.cuda.reset_peak_memory_stats(device)
        generation = train_stage(root, config, cache, model, teacher, name, device, rank, world, identity,
                                 records, generation, folder, progress, groups=groups, smoke=smoke, group=group)
        progress = None
    if smoke:
        if rank == 0:
            print(f"[smoke] PASS {len(names)} stages, {SMOKE_STEPS} updates per stage: {' '.join(names)}", flush=True)
        return
    report = dict(version=2, stage="cpt", actual_steps=records["cpt"]["steps"], recipe=config,
                  teacher_path=str(base), teacher_sha256=identity["teacher_sha256"], world_size=world,
                  training_stages=records, data_plan=plan, cache=str(cache), runtime=runtime,
                  input_tokens=records["cpt"]["input_tokens"], total_input_tokens=sum(
                      record["input_tokens"] for record in records.values()),
                  gpu_hours=sum(record["gpu_hours"] for record in records.values()))
    if formal:
        budget.verify_v2_report(report)
    if rank == 0:
        marker.write_text(f"{stamp}:{generation}")
    export_checkpoint(output, cfg, model, base, report, retry_incomplete=retry)
    if rank == 0:
        marker.unlink()
    peaks = resources(device)
    if rank == 0:
        print(f"[export] {memory_line(peaks)}", flush=True)


@record
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-config", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--smoke", action="store_true",
                      help=f"Run the first {SMOKE_STEPS} full updates per stage without reading or writing snapshots")
    args = parser.parse_args()
    if args.print_config or args.preflight:
        launch(args)
        return
    os.environ.update(NCCL_IB_DISABLE="1", NCCL_NET="Socket", NCCL_NET_PLUGIN="none")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=PROCESS_GROUP_TIMEOUT)
    try:
        group = dist.new_group(backend="gloo", timeout=PROCESS_GROUP_TIMEOUT)
        launch(args, device, group)
    finally:
        dist.destroy_process_group()


def launch(args, device=None, group=None):
    with _preflight_step("config", group):
        config = yaml.safe_load(args.config.read_text())
        budget.verify_v2_recipe(config)
        base = Path(os.getenv("LLA_QWEN_BASE") or config["base"])
        root = Path(os.getenv("LLA_V2_ROOT") or config["output_root"])
        data = Path(os.getenv("LLA_PROLONG_CACHE_ROOT") or os.getenv("LLA_PROLONG_DATA") or config["prolong"])
        if not args.print_config:
            cache = data / prolong.cache_name(base, config["context_length"])
    if args.print_config:
        tokens = sum(s["window"] * s["steps"] * s["global_batch_size"] for s in config["stages"].values())
        print(json.dumps(dict(config, base=str(base), output_root=str(root), prolong=str(data),
                              total_input_tokens=tokens, minimum_blocks=tokens // config["context_length"]
                              + config["validation_blocks"]), indent=2))
        return
    if args.preflight:
        preflight(config, base, cache, planned_world_size(), 0, formal=True)
        print("[V2] data and base preflight passed", flush=True)
        return
    # Qwen3 teacher attention at 32K cannot materialize a dense FP32
    # [1,32,32768,32768] score tensor (128 GiB) on an A800.
    torch.backends.cuda.enable_math_sdp(False)
    run(config, base, cache, root, device, group=group, smoke=args.smoke)


if __name__ == "__main__":
    main()
