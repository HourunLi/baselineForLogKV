import json
import os
from types import SimpleNamespace

import pytest
import torch

from infini_attention import evaluation
from infini_attention.budget import ulysses_budget
from infini_attention.model import SegmentCache
from lla_bench.student import file_hash


@pytest.mark.parametrize("window,segment,factor", [
    (32768, 21874, 1.49), (33792, 21874, 1.54), (66560, 26942, 2.46),
    (132096, 32010, 4.11), (263168, 37078, 7.07), (525312, 42145, 12.43),
    (1049600, 42145, 24.83),
])
def test_ulysses_cache_storage(window, segment, factor):
    cfg = SimpleNamespace(num_key_value_heads=8, head_dim=128, infini_segment_length=segment)
    weight = torch.empty(0, dtype=torch.bfloat16)
    # KV uses empty storage, only the small FP32 states need to be initialized.
    layers = [SimpleNamespace(cache=SegmentCache(cfg, 1, weight)) for _ in range(36)]
    model = SimpleNamespace(config=cfg, max_seq_length=window, model=SimpleNamespace(layers=layers))
    report = evaluation.cache_budget(model, ulysses=True)
    assert report["trained_segment_length"] == 2048
    assert report["memory_bytes"] == 19_021_824
    assert report["persistent_cache_bytes"] == 147456 * segment + 19_021_824
    assert 0 <= report["reference_logkv_bytes"] - report["persistent_cache_bytes"] < 147456
    assert round(report["reference_kv_byte_compression_factor"], 2) == factor
    assert round(report["kv_byte_compression_factor"], 2) == factor
    layers[0].cache.v = layers[0].cache.k
    with pytest.raises(ValueError, match="allocation mismatch"):
        evaluation.cache_budget(model, ulysses=True)


def test_no_budget_interpolation():
    with pytest.raises(ValueError, match="no Ulysses reference"):
        ulysses_budget(65536)


def test_pre_rope_cache_storage():
    cfg = SimpleNamespace(num_key_value_heads=8, head_dim=128, infini_segment_length=2048, infini_pre_rope=True)
    layers = [SimpleNamespace(cache=SegmentCache(cfg, 1, torch.empty(0, dtype=torch.bfloat16))) for _ in range(36)]
    model = SimpleNamespace(config=cfg, max_seq_length=1049600, model=SimpleNamespace(layers=layers))
    report = evaluation.cache_budget(model, ulysses=True)
    assert report["persistent_cache_bytes"] == 321011712 < report["reference_logkv_bytes"] == 6222144384


def test_select_unique_completed_export(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "MODELARTS_ROOT", tmp_path)
    monkeypatch.delenv("INFINI_OUTPUT_ROOT", raising=False)
    monkeypatch.delenv("INFINI_CHECKPOINT_DIR", raising=False)
    cfg = dict(model_type="qwen3", num_hidden_layers=36, hidden_size=4096, intermediate_size=12288,
               num_attention_heads=32, num_key_value_heads=8, head_dim=128, vocab_size=151936,
               tie_word_embeddings=False, max_position_embeddings=32768, infini_segment_length=2048)
    recipe = dict(segment_length=2048, context_length=32768, steps=2000, global_batch_size=128)

    def export(job, step=2000, pre_rope=False):
        folder = tmp_path / job / "cpt"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({**cfg, **({"infini_pre_rope": True} if pre_rope else {})}))
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"key": "part.safetensors"}}))
        for name in ("part.safetensors", "tokenizer.json", "tokenizer_config.json"):
            (folder / name).write_text("fixture")
        settings = dict(recipe, pre_rope=True, steps=4000, global_batch_size=64) if pre_rope else recipe
        report = dict(method="Infini-Attention", identity=dict(recipe=settings), step=step,
                      input_tokens=step * settings["global_batch_size"] * 32768,
                      files_sha256={p.name: file_hash(p) for p in folder.iterdir()},
                      file_stats={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in folder.iterdir()})
        (folder / "training.json").write_text(json.dumps(report))
        return folder

    export("trial", 1)
    with pytest.raises(ValueError, match="found 0"):
        evaluation.resolve_checkpoint()
    first = export("first")
    fresh = export("pre-rope/new", 4000, True)
    export("pre-rope/early", 2000, True)
    assert evaluation.resolve_checkpoint(pre_rope=True) == fresh
    with pytest.raises(ValueError, match="position encoding"):
        evaluation.verify_ulysses_checkpoint(first, pre_rope=True)
    with pytest.raises(ValueError, match="position encoding"):
        evaluation.verify_ulysses_checkpoint(fresh)
    assert evaluation.resolve_checkpoint() == first
    second = export("second")
    with pytest.raises(ValueError, match="found 2"):
        evaluation.resolve_checkpoint()
    monkeypatch.setenv("INFINI_CHECKPOINT_DIR", str(second))
    assert evaluation.resolve_checkpoint() == second
    shard = second / "part.safetensors"
    stat = shard.stat()
    shard.write_text("changed")
    os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="found 0"):
        evaluation.resolve_checkpoint()
    shard.unlink()
    with pytest.raises(ValueError, match="found 0"):
        evaluation.resolve_checkpoint()
