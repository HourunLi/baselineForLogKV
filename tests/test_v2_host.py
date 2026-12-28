"""Streaming export and phase-boundary checkpoints preserve the original tensor values."""

import json

import pytest
import torch
import torch.distributed as dist

from lla_bench import student, v2_checkpoint
from lla_bench.model import HAttentionLM, HConfig


def _model():
    cfg = HConfig(32, 4, 3, 64, 2, 8, 8, 1, 4, 1e-6, False, True,
                  trained_levels=7, student=True, mlp_width=64, v2=True)
    return HAttentionLM(cfg)


def test_streamed_shards_match_hf(tmp_path, monkeypatch):
    import huggingface_hub as hf
    from safetensors import torch as st

    model = _model()
    with torch.no_grad():
        model.backbone.layers[0].mixer.L.fill_(1.00001)
    layout = {k: v.to(model.config.checkpoint_dtype(k, torch.bfloat16)) for k, v in model.state_dict().items()}
    ref, out = tmp_path / "reference", tmp_path / "streamed"
    ref.mkdir()
    out.mkdir()
    hf.save_torch_state_dict(layout, ref, max_shard_size=16384)

    split, save = hf.split_torch_state_dict_into_shards, st.save_file
    sizes = []

    def emit(shard, *args, **kwargs):
        sizes.append(sum(t.nbytes for t in shard.values()))
        save(shard, *args, **kwargs)

    monkeypatch.setattr(hf, "split_torch_state_dict_into_shards", lambda state, **kw: split(state, max_shard_size=16384))
    monkeypatch.setattr(st, "save_file", emit)
    student._stream_weights(out, model.config, model, True)
    assert len(sizes) > 1 and max(sizes) <= 16384
    assert {p.name: student.file_hash(p) for p in ref.iterdir()} == {p.name: student.file_hash(p) for p in out.iterdir()}


def _export_fsdp(rank, path):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    dist.init_process_group("gloo", init_method=(path / "store").as_uri(), rank=rank, world_size=2)
    try:
        def wrap(m):
            return FSDP(m, use_orig_params=True, device_id=torch.device("cpu"))

        for separate in (False, True):
            torch.manual_seed(100)
            student_model = _model()
            for i, layer in enumerate(student_model.backbone.layers):
                student_model.backbone.layers[i] = wrap(layer)
            if separate:
                student_model.backbone.embeddings = wrap(student_model.backbone.embeddings)
                student_model.lm_head = wrap(student_model.lm_head)
            model = wrap(student_model)
            student.export_checkpoint(path / str(separate), model.config, model, path, {})
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_streamed_fsdp_export(tmp_path):
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / name).write_text("{}")
    torch.manual_seed(100)
    model = _model()
    target = tmp_path / "expected"
    student.export_checkpoint(target, model.config, model.state_dict(), tmp_path, {})
    expected = student.checkpoint_report(target, verify_all=True)["files_sha256"]
    torch.multiprocessing.spawn(_export_fsdp, args=(tmp_path,), nprocs=2)
    for separate in (False, True):
        actual = student.checkpoint_report(tmp_path / str(separate), verify_all=True)
        assert actual["files_sha256"] == expected


@pytest.mark.parametrize("complete", [True, False])
def test_boundary_ignores_adam_state(tmp_path, complete):
    model = torch.nn.Linear(64, 64)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 64)).sum().backward()
    optimizer.step()
    meta = dict(stage="kd", training_stages={"kd": {}} if complete else {})
    v2_checkpoint.save(tmp_path, 1, model, optimizer, meta)
    folder = tmp_path / "resume-1"
    keys = v2_checkpoint.dcp.FileSystemReader(folder / "state").read_metadata().state_dict_metadata
    assert any(k.startswith("optimizer.") for k in keys) != complete
    restored = torch.nn.Linear(64, 64)
    v2_checkpoint.restore(folder, restored, None)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)


def test_local_lanes_match_litdata_and_reuse_files(tmp_path, monkeypatch):
    pytest.importorskip("litdata")
    from litdata import TokensLoader
    from litdata.streaming.writer import BinaryWriter
    from lla_bench import v2_data

    cfg = dict(context_length=8, seed=19, validation_blocks=2, num_workers=0,
               stages={"cpt": dict(window=8, steps=15, global_batch_size=2)})
    writer = BinaryWriter(str(tmp_path), chunk_size=16 * 9, item_loader=TokensLoader(block_size=9))
    for i in range(2):
        writer.add_item(i, torch.arange(16 * 9, dtype=torch.int32) + i * 1000)
    writer.done()
    writer.merge()
    _, selection, _, chunks, _ = v2_data._plan(tmp_path, cfg)
    opened = []
    original = type(tmp_path).open

    def track(path, *args, **kwargs):
        f = original(path, *args, **kwargs)
        if path.name in {c["filename"] for c in chunks}:
            opened.append(f)
        return f

    monkeypatch.setattr(type(tmp_path), "open", track)
    data = torch.cat(list(v2_data.batches(tmp_path, cfg, "cpt", 0, 1)))
    positions = torch.tensor(selection["cpt"].reshape(2, -1).T.flatten())
    expected = (positions // 16 * 1000 + positions % 16 * 9)[:, None] + torch.arange(9)
    assert torch.equal(data, expected)
    assert 2 <= len(opened) <= 3 and all(f.closed for f in opened)


def test_checkpoint_reclaims_only_retired_shards_before_write(tmp_path, monkeypatch):
    slot = tmp_path / "resume-1"
    state = slot / "state"
    other = tmp_path / "resume-0" / "state"
    for directory in (state, other):
        directory.mkdir(parents=True)
        (directory.parent / "DONE").write_text("1")
        for i in range(4):
            (directory / f"__{i}_0.distcp").write_bytes(b"x" * 64)
    (state / "__0_1.distcp").touch()
    keep = ["__2_0.distcp.bak", "__02_0.distcp", "other.distcp", "__3_a.distcp"]
    for name in keep:
        (state / name).touch()
    (state / "__4_0.distcp").symlink_to(other / "__0_0.distcp")

    def write(*args, **kwargs):
        assert not (slot / "DONE").exists()
        assert {p.name for p in state.iterdir()} == {*keep, "__0_0.distcp", "__1_0.distcp", "__4_0.distcp"}
        for i in range(2):
            (state / f"__{i}_0.distcp").write_bytes(b"y" * 128)

    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(v2_checkpoint.dcp, "save", write)
    v2_checkpoint.save(tmp_path, 3, torch.nn.Linear(2, 2), None, dict(stage="kd", training_stages={"kd": {}}),
                       shard_group=object())
    assert (slot / "DONE").read_text() == "3"
    assert sum(p.stat().st_size for p in state.iterdir() if not p.is_symlink()) == 256
    assert (other.parent / "DONE").read_text() == "1"
    assert all((other / f"__{i}_0.distcp").read_bytes() == b"x" * 64 for i in range(4))


@pytest.mark.parametrize("link_slot", [True, False])
def test_checkpoint_rejects_linked_slot_or_state(tmp_path, link_slot):
    other = tmp_path / "resume-0"
    (other / "state").mkdir(parents=True)
    (other / "DONE").write_text("2")
    shard = other / "state" / "__3_0.distcp"
    shard.write_bytes(b"keep")
    slot = tmp_path / "resume-1"
    if link_slot:
        slot.symlink_to(other)
    else:
        slot.mkdir()
        (slot / "state").symlink_to(other / "state")
    with pytest.raises(ValueError, match="symlink"):
        v2_checkpoint.save(tmp_path, 3, torch.nn.Linear(2, 2), None, dict(stage="kd", training_stages={"kd": {}}))
    assert shard.read_bytes() == b"keep"
    assert (other / "DONE").read_text() == "2"


def test_v2_4cf3d03_resume_requires_same_topology_and_inputs(tmp_path):
    # Recorded source_sha256 from the last single-step smoke release.
    source = {
        "train_student.py": "ae41effcf0e0469e1b77d549182f370c8e64f918c26cf66697f1b2f12a063efe",
        "model.py": "1af618c0c99f81f1b1dec9566987000793ef8cf5e4ffa31a47c5a64d237422e6",
        "recurrence.py": "665c4069f9effca948ae74456171683515dd5947818f4feb042527e1bf6b2bfc",
        "prolong.py": "b60c6b4a7467a11436a594281d08992db468e49ae6d8c299dbbc7053f022fcab",
        "student.py": "64efa208a557867de7f24f8eb7619ec3d0fb5709f29940813a0b4ace4aea3d9e",
        "train_v2.py": "525bb8e63438ab5010406e57687f087bc7c8d21dc08751d6e36e6549fb11d6df",
        "v2_data.py": "7ea2457fc502e9120cabbc513f621a2a2dfe7ff0997c2f008790d73878f1d4bd",
        "v2_checkpoint.py": "78b7dcd48e106e925a3188cc30477cb607b5c2d8dc66cfcd292e62776e180d4d",
        "v2_loss.py": "c7455d019315665cafac7f2c9af58a14546aee4756e76f65703ec10e6f4e0dbc",
        "litgpt/chunked_loss.py": "57e3c82548c377f90514dbb889134118a7513dc97c85682343e3c878f70e8af2",
        "triton_runtime.py": "ff7e0ac8eabc5c6807a5ebea9e680b5b63dbac014bfabeb2bbe5b00fdfa18f9a",
        "triton_local.py": "5975c49b3e779d06d4f15255bee9349a099da03da5bb6cba9a029e2b51222264",
        "triton_scan.py": "8b1e4dc22d03dc73c37d55eefacb5fa61e369b8c16b6b190a9924dac814090ea",
        "triton_decode.py": "3afcb68bbf06681f6064052ff1db4283b62d27558d9c12f9588429630f7ba2c0"
    }
    folder = tmp_path / "resume-1"
    folder.mkdir()
    old = dict(source_sha256=source, fsdp=dict(strategy="HYBRID_SHARD", shard_size=8, replica_size=4),
               world_size=32, recipe={"seed": 1}, teacher_sha256="a", index_sha256="b",
               selection_sha256="c", versions={"torch": "2.11.0"})
    (folder / "DONE").write_text("1")
    (folder / "progress.json").write_text(json.dumps(dict(generation=1, identity=old)))
    current = dict(old, source_sha256={"train_v2.py": "updated"})
    assert v2_checkpoint.latest(tmp_path, current)[:2] == (1, folder)
    for key in old.keys() - {"source_sha256"}:
        with pytest.raises(ValueError, match="changed"):
            v2_checkpoint.latest(tmp_path, dict(current, **{key: None}))
    source["train_v2.py"] = "unknown"
    (folder / "progress.json").write_text(json.dumps(dict(generation=1, identity=old)))
    with pytest.raises(ValueError, match="changed"):
        v2_checkpoint.latest(tmp_path, current)
