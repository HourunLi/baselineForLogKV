"""Deterministic, disjoint ProLong blocks for all V2 stages and held-out validation."""
import hashlib
import json
import struct
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .prolong import validate_cache


def _plan(cache, config):
    from litdata import TokensLoader
    from litdata.streaming.serializers import _get_serializers

    raw = (cache / "index.json").read_bytes()
    index = json.loads(raw)
    chunks, fmt = index["chunks"], index["config"]
    if fmt.get("compression") or fmt.get("encryption") or len(fmt["data_format"]) != 1:
        raise ValueError("expected uncompressed, unencrypted ProLong token chunks")
    if len({c["filename"] for c in chunks}) != len(chunks):
        raise ValueError("duplicate ProLong chunk filename")
    context = config["context_length"]
    loader = TokensLoader(block_size=context + 1)
    loader.setup(fmt, chunks, _get_serializers(None))
    # LitData 0.2.61 TokensLoader skips a uint32 count and chunk_size+1 offsets.
    dtype = loader._dtype
    if isinstance(dtype, torch.dtype):
        dtype = torch.empty(0, dtype=dtype).numpy().dtype
    for c in chunks:
        if (dtype.kind not in "iu" or not isinstance(c["dim"], int) or c["dim"] <= 0
                or c["chunk_size"] <= 0 or c["chunk_bytes"] != 4 * (c["chunk_size"] + 2) + c["dim"] * dtype.itemsize):
            raise ValueError(f"invalid ProLong chunk dimensions or bytes: {c['filename']}")

    # Never pool a partial tail from one shard with tokens of the next.
    ends = np.cumsum([c["dim"] // (context + 1) for c in chunks])
    total = int(ends[-1])
    stages = {}
    for name, stage in config["stages"].items():
        window, steps, size = stage["window"], stage["steps"], stage["global_batch_size"]
        if min(window, steps, size) <= 0 or context % window or name == "validation":
            raise ValueError(f"invalid ProLong stage: {name}")
        parts = context // window
        blocks = ((steps + parts - 1) // parts) * size
        stages[name] = dict(window=window, steps=steps, global_batch_size=size, blocks=blocks,
                            input_tokens=steps * size * window)
    required = sum(s["blocks"] for s in stages.values())
    held_out = config["validation_blocks"]
    if held_out <= 0 or total < required + held_out:
        raise ValueError(f"insufficient ProLong blocks: available={total}, training={required}, validation={held_out}")

    rng = np.random.default_rng(config["seed"])
    ids = rng.choice(total, required + held_out, replace=False)
    selection = {}
    digest = hashlib.sha256()
    offset = 0
    for name, stage in {**stages, "validation": {"blocks": held_out}}.items():
        count = stage["blocks"]
        part = ids[offset:offset + count]
        # Preserve a uniform draw, grouping reads by randomly ordered shard within each stage.
        priorities = rng.permutation(len(chunks))[np.searchsorted(ends, part, side="right")]
        selection[name] = part[np.argsort(priorities, kind="stable")]
        digest.update(name.encode())
        digest.update(selection[name].astype("<i8", copy=False).tobytes())
        offset += count
    report = dict(total_blocks=total, total_input_tokens=total * context, required_blocks=required,
                  input_tokens=sum(s["input_tokens"] for s in stages.values()), validation_blocks=held_out,
                  chunks=len(chunks), index_sha256=hashlib.sha256(raw).hexdigest(),
                  selection_sha256=digest.hexdigest(), stages=stages)
    return report, selection, loader, chunks, ends


def inspect_cache(cache: Path, config: dict) -> dict:
    """Check every file before loading either 8B model. Shard remainders are unusable."""
    validate_cache(cache)
    report, _, _, chunks, _ = _plan(cache, config)
    for c in chunks:
        # Verify the record count and both outer offsets without reading the payload.
        with (cache / c["filename"]).open("rb") as shard:
            header = 4 * (c["chunk_size"] + 2)
            first = shard.read(8)
            shard.seek(header - 4)
            if (first != struct.pack("<II", c["chunk_size"], header)
                    or shard.read(4) != struct.pack("<I", c["chunk_bytes"])):
                raise ValueError(f"invalid ProLong chunk header: {c['filename']}")
    return report


class _Blocks(Dataset):
    """Read by global block id without a second distributed shuffle or cache eviction."""

    def __init__(self, cache, ids, loader, chunks, ends):
        self.cache, self.ids, self.loader = cache, ids, loader
        self.chunks, self.ends = chunks, ends
        self.current = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        block = int(self.ids[i])
        shard = bisect_right(self.ends, block)
        begin = int(self.ends[shard - 1]) if shard else 0
        path = str(self.cache / self.chunks[shard]["filename"])
        # Hold one mmap per worker. Each TokensLoader read also acquires its own reference.
        if shard != self.current:
            if self.current is not None:
                self.loader.close(self.current)
            self.loader.pre_load_chunk(shard, path)
            self.current = shard
        data = self.loader.load_item_from_chunk(block, shard, path, begin, 0)
        try:
            return torch.as_tensor(data).to(dtype=torch.long, copy=True)
        finally:
            self.loader.close(shard)


def batches(cache: Path, config: dict, stage_name: str, rank: int, world: int, *, start_step=0):
    """Yield [1, window+1] CPU microbatches, skipping completed global optimizer steps."""
    if not 0 <= rank < world:
        raise ValueError("invalid rank or world size")
    report, selection, loader, chunks, ends = _plan(cache, config)
    ids = selection[stage_name]
    context = config["context_length"]
    if stage_name == "validation":
        window, steps, size = context, len(ids) // world, world
        if len(ids) % world:
            raise ValueError("validation_blocks must be divisible by world size")
    else:
        stage = report["stages"][stage_name]
        window, steps, size = stage["window"], stage["steps"], stage["global_batch_size"]
    if size % world or not 0 <= start_step <= steps:
        raise ValueError(f"invalid world size or start_step for {stage_name}")
    if start_step == steps:
        return

    # Each row holds consecutive blocks for one global batch lane. Keep the same
    # global sample set even when resuming on a different number of ranks.
    parts = context // window
    first, skip = divmod(start_step, parts)
    local_ids = ids.reshape(size, -1)[rank::world, first:].T.reshape(-1)
    dataset = _Blocks(cache, local_ids, loader, chunks, ends)
    workers = config.get("num_workers", 0)
    stream = DataLoader(dataset, batch_size=size // world, num_workers=workers,
                        multiprocessing_context="spawn" if workers else None,
                        generator=torch.Generator().manual_seed(config["seed"]))
    try:
        for group, blocks in enumerate(stream, start=first):
            for part in range(skip, min(parts, steps - group * parts)):
                start = part * window
                for row in blocks:
                    yield row[None, start:start + window + 1]
            skip = 0
    finally:
        if dataset.current is not None:
            loader.close(dataset.current)
