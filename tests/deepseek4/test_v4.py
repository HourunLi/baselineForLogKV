from types import SimpleNamespace

import torch

from deepseek4.attention import Geometry, LAYOUT
from deepseek4.model import Model
from deepseek4.evaluate import stages


def tiny():
    g = Geometry(
        width=24,
        heads=4,
        dim=8,
        rotary=4,
        q_rank=12,
        groups=2,
        o_rank=8,
        index_heads=2,
        index_dim=6,
        topk=2,
        window=8,
    )
    cfg = SimpleNamespace(
        block_size=256, padded_vocab_size=79, intermediate_size=32, rope_adjustments={"factor": 2}
    )
    return Model(cfg, g, (0, 4, 128))


def test_flash_migration():
    cfg = SimpleNamespace(
        block_size=32768,
        padded_vocab_size=151936,
        intermediate_size=12288,
        n_embd=4096,
        n_layer=36,
        n_head=32,
        n_query_groups=8,
        head_size=128,
        rope_adjustments=None,
    )
    with torch.device("meta"):
        model = Model(cfg)
    assert model.layout == (0, 0) + (4, 128) * 17 == LAYOUT
    assert sum(p.numel() for p in model.parameters()) == 10_929_049_984


def test_causal_cache_and_reset():
    torch.manual_seed(5)
    model = tiny().eval()
    ids = torch.randint(79, (2, 145))
    with torch.no_grad():
        ref = model(ids)
        changed = ids.clone()
        changed[:, 75:] = (changed[:, 75:] + 1) % 79
        torch.testing.assert_close(model(changed)[:, :75], ref[:, :75], rtol=1e-5, atol=1e-5)
        model.set_kv_cache(2, 256, "cpu", torch.float32)
        for chunks in ([3, 1, 5, 7, 109, 2, 1, 16, 1], [1] * 145):
            offset, outputs = 0, []
            model.reset_kv_cache()
            for n in chunks:
                end = offset + n
                outputs.append(model(ids[:, offset:end], torch.arange(offset, end)))
                offset = end
            assert offset == 145
            torch.testing.assert_close(torch.cat(outputs, 1), ref, rtol=1e-5, atol=1e-5)
            assert all(b.attn.kv_cache.pos == 145 for b in model.transformer.h)


@torch.inference_mode()
def test_sparse_prefill_indices_and_decode(monkeypatch):
    from deepseek4 import flashmla

    torch.manual_seed(11)
    model = tiny().eval()
    state_keys = set(model.state_dict())
    for b in model.transformer.h:
        b.attn.sink.normal_()
    ids = torch.randint(79, (1, 257))
    expected = model(ids)
    calls = []

    def sparse(q, bank, indices, sink):
        assert indices.dtype == torch.int32 and indices.min() >= -1 and indices.max() < bank.size(1)
        calls.append(q.size(1))
        v = bank[:, indices[0].long().clamp_min(0)]
        logits = (q @ v.transpose(-1, -2)) * q.size(-1)**-0.5
        logits.masked_fill_(indices[:, :, None] < 0, -torch.inf)
        logits = torch.cat((logits, sink.expand(*q.shape[:-2], -1)[..., None]), -1)
        return logits.softmax(-1)[..., :-1] @ v

    monkeypatch.setattr(flashmla, "get_flashmla", lambda *args: sparse)
    model.set_kv_cache(1, 257, "cpu", torch.float32)
    assert set(model.state_dict()) == state_keys
    assert model.transformer.h[1].attn.rotary is model.transformer.h[2].attn.rotary
    chunks = [3, 5, 121, 2, 125, 1]
    actual = [model(x, p) for x, p in zip(ids.split(chunks, 1), torch.arange(257).split(chunks))]
    assert calls == [n for n in chunks if n > 1 for _ in model.layout]
    torch.testing.assert_close(torch.cat(actual, 1), expected, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_sm80_cached_dispatch(monkeypatch):
    from deepseek4 import sparse_attention
    from deepseek4.attention import Attention

    torch.manual_seed(16)
    model = tiny().eval()
    tokens = torch.randint(79, (1, 145))
    expected = model(tokens)
    calls = []

    def fused(q, local, pool, ids, limits, sink):
        if pool is not None:
            assert limits.dtype == torch.int32
        if ids is not None:
            assert ids.dtype == torch.int32
        calls.append((q.size(1), pool is not None, ids is not None))
        attn = SimpleNamespace(g=model.g, sink=sink, training=False)
        pos = torch.arange(local.size(1) - q.size(1), local.size(1))
        loc = pos[:, None] - torch.arange(min(model.g.window, local.size(1))).flip(0)
        return Attention._torch_attention(attn, q, local, loc, pool, limits, ids, None)[0]

    monkeypatch.setattr(sparse_attention, "get_sparse_attention", lambda *args: fused)
    model.set_kv_cache(1, 256, "cpu", torch.float32)
    assert model.eval_backends == dict(prefill="triton_sm80", decode_attention="triton_sm80", index_score="torch")
    chunks = [3, 124, 1, 16, 1]
    outputs = [model(x, p) for x, p in zip(tokens.split(chunks, 1), torch.arange(145).split(chunks))]
    torch.testing.assert_close(torch.cat(outputs, 1), expected, rtol=1e-5, atol=1e-5)
    assert calls[-3:] == [(1, False, False), (1, True, True), (1, True, False)]
    assert len(calls) == 3 * len(chunks)
    model.reset_kv_cache()
    torch.testing.assert_close(model(tokens[:, :3], torch.arange(3)), expected[:, :3], rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_prefill_projections_and_scored_rows(monkeypatch):
    from deepseek4._vendor.niahlogkv.eval import LogKVLM

    torch.manual_seed(2)
    lm = object.__new__(LogKVLM)
    lm._device = torch.device("cpu")
    lm.model = tiny().eval()
    tokens = torch.randint(79, (225,))
    expected = lm.model(tokens[None])
    lm.model.set_kv_cache(1, 256, "cpu", torch.float32)
    monkeypatch.delenv("DEEPSEEK4_PREFILL_CHUNK", raising=False)
    assert lm._prefill_chunk() == 2048
    monkeypatch.setenv("DEEPSEEK4_PREFILL_CHUNK", "96")
    calls = []
    for layer in lm.model.transformer.h:
        for module in (layer.attn.qb, layer.attn.ob):
            module.register_forward_hook(lambda _, args, out: calls.append(args[0].size(1)))
    projected = []
    lm.model.lm_head.register_forward_hook(lambda _, args, out: projected.append(args[0].size(1)))
    for start, rows in [(224, [1]), (148, [44, 33]), (225, [])]:
        lm.model.reset_kv_cache()
        calls.clear()
        projected.clear()
        logits = lm._forward(tokens, 0, start)
        assert calls == [96] * 12 + [33] * 6
        assert projected == rows
        torch.testing.assert_close(logits, expected[:, start:], rtol=1e-5, atol=1e-5)


def test_rope_page_reuse_and_restart():
    from deepseek4.attention import RotaryTable, rotate

    table = RotaryTable(64, "cpu", 160000, 32)
    for start, n, stride in [(1941, 2048, 1), (1920, 16, 128), (1048576, 12, 4), (0, 16, 1)]:
        pos = start + torch.arange(n) * stride
        x = torch.randn(1, n, 64)
        for inverse in (True, False):
            expected = rotate(x, pos, 160000, 32, inverse)
            actual = rotate(x, pos, 160000, 32, inverse, table, start, stride)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert table.cos.size(0) <= 2048 + 127


def test_training_signal():
    torch.manual_seed(4)
    model = tiny()
    ids = torch.randint(79, (2, 132))
    lm, idx = model(ids[:, :-1], targets=ids[:, 1:], loss_chunk_size=64)
    (lm + idx).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.transformer.h[1].attn.iq.weight.grad.norm() > 0
    assert model.transformer.h[2].attn.compressor.gate.weight.grad.norm() > 0


def test_eval_csa_preserves_global_order_across_index_tiles():
    torch.manual_seed(1)
    attn = tiny().transformer.h[1].attn
    keys = torch.randn(1, 8200, attn.g.index_dim)
    x = torch.randn(1, 4, attn.g.width)
    qr = torch.randn(1, 4, attn.g.q_rank)
    qr[:, 0].zero_()  # Exact ties must select the earliest visible blocks.
    pos = torch.arange(32797, 32801)
    visible = (pos, (pos + 1) // 4)
    with torch.no_grad():
        _, expected, _ = attn.train().index(qr, x, keys, visible)
        _, actual, _ = attn.eval().index(qr, x, keys, visible)
    assert torch.equal(actual, expected)
    assert actual[0, 0].tolist() == [0, 1]
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()


def test_protocol():
    rows = stages("32k,64k,128k,256k,512k,1m", "", True, None, 100, "per_length")
    assert [len(row["benchmark"].split(",")) for row in rows[:2]] == [49, 20]
    assert len(rows) == 14
    assert rows[-1]["overrides"]["block_size"] == 1048576 + 1024
    assert rows[-1]["overrides"]["rope_adjustments"]["factor"] == 32
    assert "ruler_qa_squad" not in rows[-1]["benchmark"]
    assert "infinitebench" not in rows[-2]["benchmark"]


def test_litgpt_base_to_trained_checkpoint_and_eval(tmp_path, monkeypatch):
    """Exercise the same LitGPT weight names, full-model CPT, save and scoring path on CPU."""
    import json
    from dataclasses import asdict
    import pytest
    import yaml

    pytest.importorskip("lightning")
    pytest.importorskip("lm_eval")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from deepseek4 import train
    from deepseek4._vendor.niahlogkv.litgpt import Config, GPT
    from deepseek4._vendor.niahlogkv import eval as evaluator

    config = Config.from_name(
        "Qwen3-8B-Base",
        n_embd=24,
        n_layer=3,
        n_head=4,
        head_size=6,
        n_query_groups=2,
        padded_vocab_size=79,
        vocab_size=79,
        intermediate_size=32,
        block_size=256,
        padding_multiple=1,
    )
    base, trained = tmp_path / "base", tmp_path / "trained"
    base.mkdir()
    trained.mkdir()
    for directory in (base, trained):
        (directory / "model_config.yaml").write_text(yaml.safe_dump(asdict(config)))
    Tokenizer(WordLevel({"[UNK]": 0, "x": 1, "[EOS]": 2}, unk_token="[UNK]")).save(str(base / "tokenizer.json"))
    (base / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "[EOS]", "bos_token": "[EOS]"})
    )
    torch.save(GPT(config).state_dict(), base / "lit_model.pth")
    g, layout = tiny().g, (0, 4, 128)
    monkeypatch.setattr(train, "Model", lambda config: Model(config, g, layout))
    monkeypatch.setattr(train, "LAYOUT", layout)
    model = train.load_model({"base_checkpoint_dir": base, "context_length": 256}, "cpu", False)
    ids = torch.randint(79, (1, 135))
    losses = model(ids[:, :-1], targets=ids[:, 1:], loss_chunk_size=64)
    sum(losses).backward()
    opt = train.optimizer(model, {"learning_rate": 5e-6, "weight_decay": 0.1})
    opt.step()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    train.save_model(model, trained, 0, False)
    monkeypatch.setattr(evaluator, "Model", lambda config: Model(config, g, layout))
    lm = evaluator.LogKVLM(str(trained), device="cpu", tokenizer_dir=str(base))
    score, _ = lm._score_tokens(ids[0, :130].tolist(), ids[0, 130:].tolist())
    assert float("-inf") < score < 0
    record = lm.compression_metrics[-1]
    assert record["processed_tokens"] == 135
    assert record["retained_slots"] == 3 * 8 + 135 // 4 + 135 // 128
    assert lm.cache_budget["persistent_cache_bytes"] > 0
    lm._generate_turns("x|x|x", "|", 2, "two-turn-smoke")
    turns = [r for r in lm.gen_metrics if r["request_type"] == "generate_turns"]
    assert [r["turn_index"] for r in turns] == [1, 2]
    assert lm.compression_metrics[-1]["turns"] == 2


def test_strict_full_plan():
    from deepseek4.evaluate import full_stages

    rows = full_stages({"long_limit": 100})
    assert len(rows) == 14
    assert all(row["optional"] == [] for row in rows)
    assert len(rows[0]["benchmark"].split(",")) == 49
    assert len(rows[1]["benchmark"].split(",")) == 20
    assert rows[0]["limit"] is None
    assert {"long_ppl_1m", "long_ppl_books_1m", "niah_turns_1m", "longbench2_1m", "babilong_1m"} == set(
        rows[-2]["benchmark"].split(",")
    )
    assert "infinitebench_256k" in rows[8]["benchmark"].split(",")


def test_ulysses_plans_preserve_native_v4_and_match_reference_limits(monkeypatch):
    import pytest
    from deepseek4.budget import ULYSSES_BYTES, cache_plan
    from deepseek4.evaluate import full_stages

    cfg = {"long_limit": 100}
    main, niah = full_stages(cfg, "main")
    assert [main["folder"], niah["folder"]] == ["main", "niah"]
    assert [len(row["benchmark"].split(",")) for row in (main, niah)] == [49, 20]
    assert niah["lengths"] == [1024, 2048, 4096, 8192, 16384, 32768]
    for row in (main, niah):
        assert not row["optional"] and row["limit"] is None
        assert row["overrides"] == {"block_size": 32768}
        assert row["cache_budget"]["persistent_cache_bytes"] == 206372864
        assert row["cache_budget"]["target_cache_bytes"] == 3244618368

    rows = full_stages(cfg, "long")
    assert len(rows) == 12
    for i, label in enumerate(("32k", "64k", "128k", "256k", "512k", "1m")):
        length = 32768 << i
        tasks, ruler = rows[2*i:2*i+2]
        assert [tasks["folder"], ruler["folder"]] == [f"long{label}/main", f"long{label}/niah"]
        suites = ["babilong", "long_ppl", "long_ppl_books", "niah_turns", "longbench2"]
        if length <= 262144:
            suites.append("infinitebench")
        assert tasks["benchmark"].split(",") == [f"{s}_{label}" for s in suites]
        assert len(ruler["benchmark"].split(",")) == (13 if i < 3 else 12)
        assert ("ruler_qa_squad" in ruler["benchmark"]) == (i < 3)
        for row in (tasks, ruler):
            assert row["lengths"] == [length] and row["limit"] == 100 and not row["optional"]
            assert row["overrides"]["block_size"] == length + 1024
            rope = row["overrides"]["rope_adjustments"]
            assert (rope["factor"] if rope else 1) == 2**i
            b = row["cache_budget"]
            assert b["persistent_cache_bytes"] == (212082688, 394797056, 760225792, 1491083264,
                                                    2952798208, 5876228096)[i]
            assert b["unused_reference_bytes"] == b["target_cache_bytes"] - b["persistent_cache_bytes"] > 0
            assert round(b["reference_kv_byte_compression_factor"], 2) == (1.54, 2.46, 4.11, 7.07, 12.43, 24.83)[i]
            assert b["kv_byte_compression_factor"] == (length + 1024) * 36 * 4096 / b["persistent_cache_bytes"]
    monkeypatch.setitem(ULYSSES_BYTES, 33792, 212082687)
    with pytest.raises(ValueError, match="above the Ulysses limit"):
        cache_plan(33792)


def test_ulysses_explicit_lengths(monkeypatch, capsys):
    import json
    import sys
    from pathlib import Path
    import pytest
    from deepseek4.evaluate import main

    def preview(*args):
        monkeypatch.setattr(sys, "argv", ["evaluate", "--ulysses", "long", *args, "--print-config"])
        main()
        return json.loads(capsys.readouterr().out)

    monkeypatch.setenv("EVAL_LENGTHS", "512k")
    original = preview()
    assert len(original["stages"]) == 12
    three = preview("--lengths", "32k,256k,1m")
    assert three["stages"] == [original["stages"][i] for i in (0, 1, 6, 7, 10, 11)]
    assert Path(three["output"]) == Path(original["output"]) / "32k-256k-1m"
    assert preview("--lengths", "1M")["stages"] == original["stages"][-2:]
    with pytest.raises(SystemExit, match="2"):
        preview("--lengths", "32k,typo")


def test_platform_rendezvous(monkeypatch):
    from deepseek4.evaluate import launch_args

    monkeypatch.setenv("MA_NUM_HOSTS", "2")
    monkeypatch.setenv("MA_VJ_NAME", "job")
    monkeypatch.setenv("MA_TASK_NAME", "worker")
    monkeypatch.setenv("VC_TASK_INDEX", "1")
    monkeypatch.setenv("MASTER_PORT", "6000")
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    args = launch_args(8, 3)
    assert args[args.index("--master_addr") + 1] == "job-worker-0.job"
    assert args[args.index("--master_port") + 1] == "6003"


def test_all_handoff_and_stop(tmp_path, monkeypatch):
    import pytest
    from deepseek4 import pipeline

    path = tmp_path / "experiment.yaml"
    output = tmp_path / "trained"
    monkeypatch.setattr(pipeline, "config", lambda _: {"output_dir": str(output), "long_limit": 100})
    monkeypatch.setattr(pipeline, "gpu_count", lambda: 2)
    for name in ("LONG_PPL_DATA", "LONG_PPL_BOOKS"):
        monkeypatch.setenv(name, str(tmp_path / name))
    calls = []

    def run(cmd, check):
        assert check
        calls.append(cmd)

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    pipeline.run("all", path)
    assert len(calls) == 4
    assert "deepseek4.preflight" in calls[0]
    assert "--prepare" in calls[1]
    assert "deepseek4.train" in calls[2] and "--prepare" not in calls[2]
    assert calls[3][-3:] == ["--full", "--checkpoint", str(output)]

    output.mkdir()
    (output / "lit_model.pth").touch()
    (output / "model_config.yaml").touch()
    record = output / "training.json"
    record.touch()
    calls.clear()
    pipeline.run("all", path)
    assert len(calls) == 1
    assert calls[0][-3:] == ["--full", "--checkpoint", str(output)]
    calls.clear()
    pipeline.run("train", path)
    assert not calls
    record.unlink()
    (output / "model_config.yaml").unlink()
    for mode in ("all", "train"):
        with pytest.raises(RuntimeError, match="Partial final export"):
            pipeline.run(mode, path)
    assert not calls
    (output / "lit_model.pth").unlink()

    def fail(cmd, check):
        run(cmd, check)
        if "deepseek4.train" in cmd and "--prepare" not in cmd:
            raise RuntimeError("train failed")

    calls.clear()
    monkeypatch.setattr(pipeline.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="train failed"):
        pipeline.run("all", path)
    assert len(calls) == 3


def test_reference_training_budget():
    import pytest
    from deepseek4 import train

    cfg = train.config(train.DEFAULT)
    assert train.accumulation_steps(cfg, 8) == 16
    assert cfg["steps"] * cfg["global_batch_size"] * cfg["context_length"] == 8_388_608_000
    assert train.learning_rate(cfg, 0) == pytest.approx(5e-8)
    assert train.learning_rate(cfg, 99) == train.learning_rate(cfg, 100) == 5e-6
    assert train.learning_rate(cfg, 1999) == pytest.approx(3.000001367e-6, abs=1e-15)
    with pytest.raises(ValueError):
        train.accumulation_steps(cfg, 3)


def test_reference_chunks_and_resume(tmp_path):
    import pytest

    litdata = pytest.importorskip("litdata")
    from litdata.streaming.cache import Cache
    from deepseek4.data import make_loader, reference_chunks

    (tmp_path / "tokenizer.json").write_bytes(b"test tokenizer")
    cfg = dict(
        base_checkpoint_dir=tmp_path,
        data_dir=tmp_path,
        tokenized_dir=None,
        training_data="niahlogkv_chunks",
        seed=42,
        context_length=8,
        micro_batch_size=1,
        num_workers=0,
    )
    directory = reference_chunks(cfg)
    directory.mkdir()
    writer = Cache(str(directory), chunk_size=36, item_loader=litdata.TokensLoader(block_size=9))
    for i in range(32):
        writer[i] = torch.arange(i * 9, i * 9 + 9)
    writer.done()
    writer.merge()
    loader, record = make_loader(cfg)
    assert record["path"] == str(directory)
    batches = iter(loader)
    first = next(batches)
    next(batches)
    resumed, _ = make_loader(cfg)
    resumed.load_state_dict(loader.state_dict())
    torch.testing.assert_close(next(iter(resumed)), next(batches))

    reference = litdata.StreamingDataset(
        str(directory), item_loader=litdata.TokensLoader(block_size=9), shuffle=True, seed=42
    )
    reference_loader = litdata.StreamingDataLoader(
        reference, batch_size=1, num_workers=0, pin_memory=True, drop_last=True
    )
    torch.testing.assert_close(next(iter(reference_loader)), first)


def recipe_manifest():
    from deepseek4 import train

    return dict(dict.fromkeys(train.RESUME_KEYS, 1), config=train.config(train.DEFAULT), git="original")


def test_initialize_recipe_in_precreated_output(tmp_path):
    import json
    import pytest
    from deepseek4.train import initialize_recipe

    manifest = recipe_manifest()
    recipe = tmp_path / "recipe.json"
    (tmp_path / "recipe.tmp").write_text("partial")
    initialize_recipe(tmp_path, manifest)
    stored = recipe.read_bytes()
    initialize_recipe(tmp_path, dict(manifest, git="new"))
    assert recipe.read_bytes() == stored
    # Legacy recipes lack a separate resume identity.
    recipe.write_text(json.dumps(manifest))
    checkpoint = tmp_path / "checkpoint-00000400"
    checkpoint.mkdir()
    initialize_recipe(tmp_path, dict(manifest, git="new"))
    with pytest.raises(ValueError, match="world_size"):
        initialize_recipe(tmp_path, dict(manifest, world_size=8))
    for name in ("training.json", "lit_model.pth", "model_config.yaml"):
        artifact = tmp_path / name
        artifact.write_bytes(b"original")
        with pytest.raises(FileExistsError, match=name):
            initialize_recipe(tmp_path, manifest)
        assert artifact.read_bytes() == b"original"
        artifact.unlink()
    assert json.loads(recipe.read_text()) == manifest
    recipe.unlink()
    with pytest.raises(FileExistsError, match="without"):
        initialize_recipe(tmp_path, manifest)
    assert checkpoint.is_dir() and not recipe.exists()
    assert (tmp_path / "recipe.tmp").read_text() == "partial"


def test_training_code_never_deletes():
    from pathlib import Path
    for name in ("train.py", "pipeline.py"):
        source = (Path(__file__).resolve().parents[2] / "deepseek4" / name).read_text()
        assert not any(call in source for call in ("rmtree", ".unlink(", "os.remove", "shutil.move"))


def test_checkpoint_publication_without_rename(tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock

    import pytest
    from deepseek4.train import initialize_recipe, latest_checkpoint, restore_progress, save_progress

    def unsupported(*args):
        raise OSError("rename unsupported")

    monkeypatch.setattr(Path, "replace", unsupported)
    monkeypatch.setattr(Path, "rename", unsupported)
    (tmp_path / "recipe.tmp").write_text("old temporary file")
    import os
    import shutil
    from deepseek4.train import save_model

    monkeypatch.setattr(shutil, "rmtree", unsupported)
    monkeypatch.setattr(Path, "unlink", unsupported)
    monkeypatch.setattr(os, "remove", unsupported)
    initialize_recipe(tmp_path, recipe_manifest())
    initialize_recipe(tmp_path, recipe_manifest())
    save_model(tiny(), tmp_path, 0, False)
    with pytest.raises(FileExistsError):
        save_model(tiny(), tmp_path, 0, False)
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters())
    loader = Mock()
    loader.state_dict.return_value = {"position": 123}
    old = tmp_path / "step-00000001"
    old.mkdir()
    partial = tmp_path / "checkpoint-00000002"
    partial.mkdir()
    (partial / "rank-0.pt").write_bytes(b"partial")
    assert latest_checkpoint(tmp_path) == old
    save_progress(tmp_path, 2, model, opt, loader, 1.5, 0, 1)
    assert latest_checkpoint(tmp_path) == partial
    assert restore_progress(partial, model, opt, loader, 0) == 1.5
    loader.load_state_dict.assert_called_once_with({"position": 123})
    with pytest.raises(FileExistsError):
        save_progress(tmp_path, 2, model, opt, loader, 2.5, 0, 1)


def test_mmap_export_strict_load(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from deepseek4._vendor.niahlogkv import eval as evaluator
    from deepseek4.train import save_model

    original = tiny().to(torch.bfloat16)
    save_model(original, tmp_path, 0, False)
    load = Mock(wraps=torch.load)
    monkeypatch.setattr(torch, "load", load)
    weights = evaluator._load_lit_model_checkpoint(str(tmp_path), map_location="cpu")
    assert load.call_args.kwargs["mmap"] is True
    restored = tiny()
    restored.load_state_dict(weights, strict=True, assign=True)
    for expected, actual in zip(original.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
