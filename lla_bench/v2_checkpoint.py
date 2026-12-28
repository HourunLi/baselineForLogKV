"""Two rolling sharded snapshots. Publish a slot only after every writer finishes."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystem
from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_state_dict, set_model_state_dict, set_state_dict


class BucketFileSystem(FileSystem):
    def rename(self, path, new_path):
        # Object storage mounts need not implement atomic rename.
        shutil.copyfile(path, new_path)
        Path(path).unlink()


def barrier():
    if dist.is_initialized():
        dist.barrier()


def latest(root, identity):
    candidates = []
    for slot in (0, 1):
        folder = root / f"resume-{slot}"
        marker = folder / "DONE"
        if marker.is_file() and marker.read_text():
            meta = json.loads((folder / "progress.json").read_text())
            if marker.read_text() != str(meta["generation"]):
                continue
            old = meta["identity"]
            if old != identity:
                source = old.get("source_sha256")
                digest = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
                expected = dict(identity, source_sha256=source)
                if digest in {
                    "e7caf5d766663122bee771f992cb917c65ce23a60fac85013239e80cce989054",
                    "b599f05639c331858c6a9e87ed7ed862faa4fee65d075b6f291046cd430c5478",
                    "7af6eb706e99df4c3b9c1cc579305acdd37061d91c3dc882da7c08eea28a7a25",
                    "586608005eff7a5ef2b4b1dc18d4db1df3c292a200f0178b0035192766994347",
                }:
                    # Only known pre-topology FULL_SHARD snapshots can be resharded on resume.
                    expected.pop("fsdp", None)
                elif digest != "d9d3f6feea59916b10dc5d31a6b2c58c0b5ab6ef685ae6b0d7066ebbee3e76d1":  # 4cf3d03
                    raise ValueError(f"V2 code changed since {folder}")
                if old != expected:
                    raise ValueError(f"V2 recipe, data, teacher, world size or code changed since {folder}")
            candidates.append((meta["generation"], folder, meta))
    return max(candidates) if candidates else (0, None, None)


def save(root, generation, model, optimizer, meta, *, shard_group=None):
    folder = root / f"resume-{generation % 2}"
    primary = not dist.is_initialized() or dist.get_rank() == 0
    if primary:
        directory = folder / "state"
        if folder.is_symlink() or directory.is_symlink():
            raise ValueError(f"Refusing checkpoint directory symlink in {folder}")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "DONE").unlink(missing_ok=True)
        if shard_group is not None and directory.exists():
            # Reclaim retired FULL_SHARD files before writing larger hybrid shards.
            width = dist.get_world_size(shard_group)
            for path in directory.iterdir():
                match = re.fullmatch(r"__(0|[1-9][0-9]*)_(0|[1-9][0-9]*)\.distcp", path.name)
                if match and (int(match[1]) >= width or match[2] != "0") and not path.is_symlink() and path.is_file():
                    path.unlink()
    barrier()
    # FSDP optimizer state collection can involve all ranks, including replicas.
    # Each transition creates a fresh AdamW, so only in-stage resumes need its moments.
    if meta["stage"] in meta["training_stages"]:
        state = dict(model=get_model_state_dict(model))
    else:
        weights, moments = get_state_dict(model, optimizer)
        state = dict(model=weights, optimizer=moments)
    if shard_group is None or 0 in dist.get_process_group_ranks(shard_group):
        writer = dcp.FileSystemWriter(folder / "state", overwrite=True)
        writer.fs = BucketFileSystem()
        dcp.save(state, storage_writer=writer, process_group=shard_group)
    barrier()
    if primary:
        (folder / "progress.json").write_text(json.dumps(dict(meta, generation=generation), indent=2))
        (folder / "DONE").write_text(str(generation))
    barrier()


def restore(folder, model, optimizer, *, shard_group=None):
    if optimizer is None:
        # Reading just the model also works with older complete snapshots containing AdamW.
        weights = get_model_state_dict(model)
        dcp.load(dict(model=weights), checkpoint_id=folder / "state", process_group=shard_group)
        set_model_state_dict(model, model_state_dict=weights)
        return
    weights, moments = get_state_dict(model, optimizer)
    dcp.load(dict(model=weights, optimizer=moments), checkpoint_id=folder / "state", process_group=shard_group)
    set_state_dict(model, optimizer, model_state_dict=weights, optim_state_dict=moments)
