"""Pinned 825M loading, budget and native launch contracts, no network or CUDA."""
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from lla_bench import budget, download
from lla_bench.model import HAttentionLM, HConfig, MixerCache


def test_published_layout_and_bytes():
    with torch.device("meta"):
        model = HAttentionLM(budget.PUBLISHED)
    assert sum(p.numel() for p in model.parameters()) == 825_465_312
    assert len(model.state_dict()) == 297
    for window, expected in [(33792, 529041408), (263168, 628131840), (1049600, 694192128)]:
        cache = MixerCache(replace(budget.PUBLISHED, block_size=window), 1, "meta", torch.bfloat16)
        allocated = 21 * sum(t.nbytes for t in cache.buffers())
        plan = budget.ulysses_budget(window, allocated, published=True)
        assert plan["dense_persistent_cache_bytes"] == window * 147456
        assert allocated == expected < plan["target_cache_bytes"] == budget.P3_BYTES[window]
    with pytest.raises(ValueError, match="allocation mismatch"):
        budget.ulysses_budget(33792, allocated, published=True)


def test_published_source_after_copy_and_native_scoring(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from lla_bench.eval import NativeLM

    cfg = HConfig(16, 4, 1, 32, 1, 4, 8, 2, 4, 1e-5, False, True)
    monkeypatch.setattr(budget, "PUBLISHED", cfg)
    model = HAttentionLM(cfg)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    config = dict(asdict(cfg), model_type="hattention", hidden_act="silu", residual_in_fp32=False, tie_word_embeddings=False)
    (tmp_path / "config.json").write_text(json.dumps(config))
    tok = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="[EOS]").save_pretrained(tmp_path)
    files = {f.name: (f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()) for f in tmp_path.iterdir()}
    monkeypatch.setattr(download, "FILES", files)
    old = download.published_source(tmp_path)
    weight = tmp_path / "model.safetensors"
    os.utime(weight, (1, 1))
    with pytest.raises(ValueError, match="changed"):
        download.published_source(tmp_path, verified=old)
    verified = download.published_source(tmp_path)
    monkeypatch.setenv("LLA_NATIVE_MANIFEST", json.dumps(verified))
    monkeypatch.setenv("LLA_ULYSSES", "native")
    monkeypatch.setenv("LOGKV_EVAL_PREFILL_CHUNK", "2")
    lm = NativeLM(tmp_path, "cpu", dict(block_size=33792))
    assert lm.checkpoint_source == verified
    score, _ = lm._score_tokens([2, 2], [2, 1])
    assert -float("inf") < score <= 0
    assert lm.compression_metrics[-1]["dense_kv_bytes"] == 4 * 147456
    assert lm.cache_budget["target_cache_bytes"] == 3233008512
    prediction, = lm.generate_until([SimpleNamespace(args=("hello", {"max_gen_toks": 2}))])
    assert isinstance(prediction, str)
    assert lm.compression_metrics[-1]["request_type"] == "generate_until"
    data = weight.read_bytes()
    weight.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    os.utime(weight, (1, 1))
    with pytest.raises(ValueError, match="model.safetensors"):
        download.published_source(tmp_path)


def test_native_presets_ignore_student_and_partial_eval_environment(tmp_path):
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
               LLA_NATIVE_DIR=str(tmp_path), LLA_CHECKPOINT_DIR="/student", LLA_NIAH_DATA_TOKENIZER_DIR="/wrong",
               LIMIT="1", EVAL_LENGTHS="512k", EVAL_MAIN="1", EVAL_SUITES="ppl", NIAH_ONLY="1", LLA_ULYSSES="main")

    def preview(name):
        log = subprocess.check_output(["bash", "majob.sh", f"configs/lla_825m_{name}.yaml", "--print-config"],
                                      cwd=Path(__file__).resolve().parents[1], env=env, text=True)
        assert f"Checkpoint: {tmp_path}" in log and f"NIAH data tokenizer: {tmp_path}" in log
        assert "main limit: all; long limit: 100" in log
        return log

    log = preview("3")
    stages = [line.split("|") for line in log.splitlines() if "|" in line]
    assert len(stages) == 3 and "\nMain:" not in log
    assert [json.loads(line) for line in log.splitlines() if line.startswith("{")] == [
        budget.ulysses_budget(window, published=True) for window in (33792, 263168, 1049600)]
    for stage, length, tasks in zip(stages, [32768, 262144, 1048576], [19, 18, 17]):
        _, cfg, lengths, main, ruler, optional = stage
        assert not optional and json.loads(cfg) == {"block_size": length + 1024}
        assert json.loads(lengths) == [length] and len(main.split(",")) + len(ruler.split(",")) == tasks
    log = preview("calibration")
    assert "Main: none" in log and "|" not in log
    assert "niah_single_3,niah_multikey_1,niah_multiquery,niah_multivalue at [4096, 8192, 16384]" in log
