"""Exercise the actual five-stage loop on tiny local Qwen3 and LitData files."""
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import yaml

from lla_bench import budget, prolong, train_v2, v2_checkpoint
from lla_bench.model import HAttentionLM, HConfig
from lla_bench.student import checkpoint_report


def fixture(tmp, blocks=24):
    pytest.importorskip("litdata")
    from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from litdata.streaming.writer import BinaryWriter
    from litdata import TokensLoader

    torch.manual_seed(100)
    base = tmp / "teacher"
    cfg = Qwen3Config(hidden_size=16, num_hidden_layers=2, intermediate_size=48, head_dim=8,
                      num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
                      tie_word_embeddings=False, sliding_window=None)
    Qwen3ForCausalLM(cfg).save_pretrained(base)
    tok = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "word": 2}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="[EOS]").save_pretrained(base)
    cache = tmp / prolong.cache_name(base, 32)
    cache.mkdir()
    writer = BinaryWriter(str(cache), chunk_size=128, item_loader=TokensLoader(block_size=33))
    for i in range(blocks):
        writer.add_item(i, torch.randint(0, 32, (33,), dtype=torch.int32))
    writer.done()
    writer.merge()
    recipe = yaml.safe_load(Path("configs/lla_8b_v2_train.yaml").read_text())
    recipe.update(context_length=32, validation_blocks=2, save_interval=2, num_workers=0,
                  lr=0.001, mixer_lr=0.002, dynamics_lr=0.003)
    for s, window, steps in zip(recipe["stages"].values(), [8, 16, 32, 16, 32], [4, 2, 1, 3, 3], strict=True):
        s.update(window=window, steps=steps, global_batch_size=2, warmup_steps=1)
    return recipe, base, cache


def verify(root):
    path = root / "cpt"
    report = checkpoint_report(path, verify_all=True)
    assert report["total_input_tokens"] == 480
    assert len(report["training_stages"]["align4k"]["validation"]["per_layer_relative_mse"]) == 2
    assert report["training_stages"]["cpt"]["validation"]["ppl"] > 0
    with pytest.raises(ValueError, match="formal"):
        budget.verify_v2_report(report)
    model = HAttentionLM.load(path, HConfig.read(path / "config.json", 67), "cpu", dtype=torch.float32)
    assert model.config.v2
    model.set_cache()
    with torch.no_grad():
        logits = model(torch.arange(16)[None, :], input_pos=range(16))
        assert torch.isfinite(logits).all()
    return model.state_dict()


def test_train_resume(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    full, restart = tmp_path / "full", tmp_path / "resume"
    train_v2.run(*args, full, torch.device("cpu"), formal=False)
    expected = verify(full)
    save = v2_checkpoint.save

    def interrupt(root, generation, model, optimizer, meta):
        save(root, generation, model, optimizer, meta)
        if meta["stage"] == "kd" and meta["step"] == 2:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(v2_checkpoint, "save", interrupt)
        with pytest.raises(InterruptedError):
            train_v2.run(*args, restart, torch.device("cpu"), formal=False)
    with pytest.raises(ValueError, match="changed"):
        train_v2.run(dict(args[0], seed=10), *args[1:], restart, torch.device("cpu"), formal=False)
    def interrupt_export(path, *args, **kwargs):
        path.mkdir()
        (path / "model.safetensors").write_bytes(b"interrupted")
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(train_v2, "export_checkpoint", interrupt_export)
        with pytest.raises(InterruptedError):
            train_v2.run(*args, restart, torch.device("cpu"), formal=False)
    with monkeypatch.context() as patch:
        patch.setattr(train_v2, "load_teacher", lambda *a: pytest.fail("CPT restore loaded the 8B teacher"))
        train_v2.run(*args, restart, torch.device("cpu"), formal=False)
    torch.testing.assert_close(verify(restart), expected, atol=0, rtol=0)
    with pytest.raises(FileExistsError):
        train_v2.run(*args, restart, torch.device("cpu"), formal=False)


def worker(rank, tmp, args):
    dist.init_process_group("gloo", init_method=(tmp / "rendezvous").as_uri(), rank=rank, world_size=2)
    try:
        root = tmp / "fsdp"
        save = v2_checkpoint.save

        def interrupt(folder, generation, model, optimizer, meta):
            save(folder, generation, model, optimizer, meta)
            if (meta["stage"], meta["step"]) in (("align4k", 2), ("cpt", 2)):
                raise InterruptedError

        v2_checkpoint.save = interrupt
        try:
            for _ in range(2):
                with pytest.raises(InterruptedError):
                    train_v2.run(*args, root, torch.device("cpu"), formal=False)
        finally:
            v2_checkpoint.save = save
        train_v2.run(*args, root, torch.device("cpu"), formal=False)
    finally:
        dist.destroy_process_group()


def test_two_rank_fsdp(tmp_path):
    args = fixture(tmp_path)
    torch.multiprocessing.spawn(worker, args=(tmp_path, args), nprocs=2)
    verify(tmp_path / "fsdp")


def test_offline_preflight_counts_modelarts_workers(monkeypatch, tmp_path):
    monkeypatch.setenv("MA_NUM_GPUS", "8")
    monkeypatch.setenv("MA_NUM_HOSTS", "8")
    monkeypatch.delenv("GPUS_PER_NODE", raising=False)
    size = train_v2.planned_world_size()
    assert size == 64
    cfg = yaml.safe_load(Path("configs/lla_8b_v2_train.yaml").read_text())
    with pytest.raises(ValueError, match="world size 64"):
        train_v2.preflight(cfg, tmp_path, tmp_path, size, 0, formal=False)
    monkeypatch.setenv("GPUS_PER_NODE", "4")
    assert train_v2.planned_world_size() == 32


def test_incomplete_checkpoint_is_ignored(tmp_path):
    folder = tmp_path / "resume-0"
    folder.mkdir()
    (folder / "progress.json").write_text("interrupted")
    (folder / "DONE").touch()
    assert v2_checkpoint.latest(tmp_path, {}) == (0, None, None)


def test_frozen_teacher_storage_released_at_fp32_wrap():
    from lla_bench.student import convert
    from tests.test_v2_model import qwen

    teacher = qwen().bfloat16()
    original = {k: v.clone() for k, v in teacher.state_dict().items()}
    student = convert(teacher, 32, v2=True, borrow_frozen=True).requires_grad_(False)
    borrowed = {p.data_ptr() for p in teacher.parameters()}
    for name, p in student.named_parameters():
        assert (p.data_ptr() in borrowed) == (".mixer." not in name)
    model = train_v2.wrap_student(student, torch.device("cpu"), 1)
    with torch.no_grad():
        for p in model.parameters():
            assert p.dtype == torch.float32 and p.data_ptr() not in borrowed
            p.add_(1)
    torch.testing.assert_close(teacher.state_dict(), original, rtol=0, atol=0)
    assert all(not p.requires_grad for p in teacher.parameters())


def test_shared_reduction_and_norm_clipping():
    config = yaml.safe_load(Path("configs/lla_8b_v2_train.yaml").read_text())
    spec = config["stages"]["kd"]
    model = torch.nn.Linear(2, 2)
    optim = train_v2.build_optimizer(model, config, False, torch.device("cpu"))
    model.weight.grad = torch.full_like(model.weight, 2)
    model.bias.grad = torch.zeros_like(model.bias)
    loss, norm = train_v2.update(model, optim, config, spec, 1, torch.tensor(16.))
    assert norm == 4 and loss == .5
    assert optim.state[model.weight]["exp_avg"].norm().item() == pytest.approx(.1)
    model.weight.grad = torch.full_like(model.weight, float("nan"))
    with pytest.raises(FloatingPointError):
        train_v2.update(model, optim, config, spec, 2, torch.tensor(1.))
