"""Two rolling sharded snapshots. Publish a slot only after every writer finishes."""
import json
import shutil
from pathlib import Path

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystem
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict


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
            if meta["identity"] != identity:
                raise ValueError(f"V2 recipe, data, teacher, world size or code changed since {folder}")
            candidates.append((meta["generation"], folder, meta))
    return max(candidates) if candidates else (0, None, None)


def save(root, generation, model, optimizer, meta):
    folder = root / f"resume-{generation % 2}"
    primary = not dist.is_initialized() or dist.get_rank() == 0
    if primary:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "DONE").unlink(missing_ok=True)
    barrier()
    writer = dcp.FileSystemWriter(folder / "state", overwrite=True)
    writer.fs = BucketFileSystem()
    weights, moments = get_state_dict(model, optimizer)
    dcp.save(dict(model=weights, optimizer=moments), storage_writer=writer)
    barrier()
    if primary:
        (folder / "progress.json").write_text(json.dumps(dict(meta, generation=generation), indent=2))
        (folder / "DONE").write_text(str(generation))
    barrier()


def restore(folder, model, optimizer):
    weights, moments = get_state_dict(model, optimizer)
    dcp.load(dict(model=weights, optimizer=moments), checkpoint_id=folder / "state")
    set_state_dict(model, optimizer, model_state_dict=weights, optim_state_dict=moments)
