import hashlib
import json
from pathlib import Path

import pytest
import torch
import yaml

from lla_bench.v2_data import batches, inspect_cache

pytest.importorskip("litdata")
from litdata import TokensLoader
from litdata.streaming.writer import BinaryWriter


@pytest.fixture
def corpus(tmp_path):
    # Each shard has two [16 + 1] blocks and a 12-token tail. Pooling tails
    # across shards would overstate capacity by 14 blocks.
    writer = BinaryWriter(str(tmp_path), chunk_size=46, item_loader=TokensLoader(block_size=17))
    for i in range(20):
        writer.add_item(i, i * 100 + torch.arange(46, dtype=torch.int32))
    writer.done()
    writer.merge()
    stages = {name: dict(window=window, steps=steps, global_batch_size=4)
              for name, window, steps in (("align4k", 2, 16), ("align16k", 8, 2), ("align32k", 16, 1),
                                          ("kd", 4, 4), ("cpt", 16, 3))}
    return tmp_path, dict(context_length=16, validation_blocks=8, stages=stages, seed=42, num_workers=0)


def test_disjoint_stages_ranks_and_resume(corpus):
    cache, cfg = corpus
    plan = inspect_cache(cache, cfg)
    assert (plan["total_blocks"], plan["required_blocks"], plan["validation_blocks"]) == (40, 32, 8)
    assert plan["index_sha256"] == hashlib.sha256((cache / "index.json").read_bytes()).hexdigest()
    assert plan == json.loads(json.dumps(inspect_cache(cache, cfg)))
    assert plan["selection_sha256"] != inspect_cache(cache, dict(cfg, seed=43))["selection_sha256"]
    seen = set()
    for name in [*cfg["stages"], "validation"]:
        width = cfg["stages"].get(name, {}).get("window", 16)
        for rank in range(4):
            rows = list(batches(cache, cfg, name, rank, 4))
            assert all(r.shape == (1, width + 1) and r.dtype == torch.long and r.device.type == "cpu" for r in rows)
            assert len(rows) == (2 if name == "validation" else cfg["stages"][name]["steps"])
            for start in range(0, len(rows), 16 // width):
                pieces = rows[start:start + 16 // width]
                first = pieces[0][0, 0].item()
                assert first not in seen
                seen.add(first)
                for i, row in enumerate(pieces):
                    assert torch.equal(row[0], first + i * width + torch.arange(width + 1))
    assert seen == {100 * i + j for i in range(20) for j in (0, 17)}

    # Resume mid-block and cross a block boundary, including changed world size.
    expected = torch.cat(list(batches(cache, cfg, "align4k", 0, 1)))[5 * 4:].reshape(-1, 4, 3)
    for world in (1, 2, 4):
        actual = [torch.cat(list(batches(cache, cfg, "align4k", rank, world, start_step=5))) for rank in range(world)]
        assert torch.equal(torch.stack(actual, dim=1).reshape(-1, 4, 3), expected)
    assert not list(batches(cache, cfg, "align4k", 0, 2, start_step=16))


def test_workers_preserve_order(corpus):
    cache, cfg = corpus
    expected = list(batches(cache, cfg, "kd", 0, 2))
    rows = list(batches(cache, dict(cfg, num_workers=2), "kd", 0, 2))
    assert torch.equal(torch.cat(rows), torch.cat(expected))


def test_insufficient_cache_and_bad_partitions(corpus):
    cache, cfg = corpus
    with pytest.raises(ValueError, match="available=40, training=32, validation=9"):
        inspect_cache(cache, dict(cfg, validation_blocks=9))
    for name in ("align4k", "validation"):
        with pytest.raises(ValueError, match="world size"):
            next(batches(cache, cfg, name, 0, 3))
    with pytest.raises(ValueError, match="start_step"):
        next(batches(cache, cfg, "cpt", 0, 1, start_step=4))
    cfg["stages"]["align4k"]["window"] = 3
    with pytest.raises(ValueError, match="invalid ProLong stage"):
        inspect_cache(cache, cfg)


@pytest.mark.parametrize("damage", ["missing", "truncated", "header", "dim", "duplicate"])
def test_reject_damaged_shards(corpus, damage):
    cache, cfg = corpus
    path = cache / "index.json"
    index = json.loads(path.read_bytes())
    chunk = index["chunks"][-1]
    shard = cache / chunk["filename"]
    if damage == "missing":
        shard.unlink()
    elif damage == "truncated":
        shard.write_bytes(shard.read_bytes()[:-4])
    elif damage == "header":
        shard.write_bytes(bytes(4) + shard.read_bytes()[4:])
    elif damage == "duplicate":
        chunk["filename"] = index["chunks"][0]["filename"]
    else:
        chunk["dim"] += 1
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="ProLong chunk"):
        inspect_cache(cache, cfg)


def test_formal_schedule_block_budget(tmp_path):
    # Scale only the token dimension down by 4096 to fit a real local LitData fixture.
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/lla_8b_v2_train.yaml").read_text())
    cfg["context_length"] //= 4096
    for s in cfg["stages"].values():
        s["window"] //= 4096
    dim = 150656 * (cfg["context_length"] + 1)
    writer = BinaryWriter(str(tmp_path), chunk_size=dim, item_loader=TokensLoader(block_size=9))
    writer.add_item(0, torch.arange(dim, dtype=torch.int32))
    writer.done()
    writer.merge()
    plan = inspect_cache(tmp_path, cfg)
    assert [s["blocks"] for s in plan["stages"].values()] == [2048, 2048, 2048, 16384, 128000]
    assert plan["required_blocks"] == 150528 and plan["validation_blocks"] == 128
    assert plan["input_tokens"] * 4096 == 4_932_501_504
