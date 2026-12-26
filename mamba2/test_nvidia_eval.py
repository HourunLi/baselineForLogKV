"""Run without CUDA, network access or NVIDIA assets."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import fetch_nvidia as release
import nvidia_model as nv
from test_nvidia_model import _tiny_release


def test_four_length_plan_and_legacy(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("NVIDIA_MAMBA_DIR", str(tmp_path))
    monkeypatch.delenv("NVIDIA_MAMBA_RESULTS", raising=False)
    monkeypatch.setenv("EVAL_MAIN", "1")
    monkeypatch.setenv("LIMIT", "2")
    monkeypatch.setenv("EVAL_LENGTHS", "64k")
    monkeypatch.setenv("NIAH_ONLY", "1")
    preview = subprocess.check_output(["bash", "majob.sh", "exp/nvidia_3.yaml", "--print-config"],
                                      cwd=root, text=True)
    assert f"Checkpoint: {tmp_path}" in preview and "Main line: 0. Per-task limit: 100" in preview
    rows = [line.split("|") for line in preview.splitlines() if "|" in line]
    lengths = [32768, 131072, 262144, 1048576]
    assert [json.loads(row[2]) for row in rows] == [[length] for length in lengths]
    assert [json.loads(row[1])["block_size"] for row in rows] == [length + 1024 for length in lengths]
    assert rows[1][0].endswith("/long-4/long128k")
    assert rows[1][3] == rows[0][3].replace("_32k", "_128k")
    assert rows[1][4] == rows[0][4] and "ruler_qa_squad" in rows[1][4]
    assert [len(row[3].split(",")) + len(row[4].split(",")) for row in rows] == [19, 19, 18, 17]
    assert all(not row[5] and "long_ppl_books" in row[3] and "niah_turns" in row[3] for row in rows)
    assert not (tmp_path / "release").exists()
    old = subprocess.check_output(["bash", "eval.sh", "exp/eval_full.yaml", "--print-config"],
                                  cwd=root, text=True)
    assert "Architecture: Qwen/Qwen3-8B-Base." in old


@pytest.mark.parametrize("window,reference", [
    (33792, 3233008512), (132096, 4731709824), (263168, 5474874240), (1049600, 6222144384),
])
def test_verified_native_adapter(tmp_path, monkeypatch, window, reference):
    from eval import MambaEval

    monkeypatch.delenv("NVIDIA_VERIFIED_FILES", raising=False)
    path = tmp_path / release.MODEL
    path.parent.mkdir(parents=True)
    torch.save({"model": _tiny_release()}, path)
    (tmp_path / release.SPM).write_bytes(b"test")
    vocab = {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3, "word": 4, "answer": 5}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')
    (tmp_path / "generation_config.json").write_text('{"bos_token_id":2,"eos_token_id":3}')
    files = {n: release.sha256(tmp_path / n) for n in [*release.FILES, *release.TOKENIZER_FILES]}
    (tmp_path / "nvidia.json").write_text(json.dumps(dict(repo=release.REPO, revision=release.REVISION, sha256=files)))
    with pytest.raises(ValueError, match="Unexpected release"):
        release.verify(tmp_path)
    monkeypatch.setattr(release, "FILES", {n: ((tmp_path/n).stat().st_size, files[n]) for n in release.FILES})
    monkeypatch.setattr("eval.NvidiaTokenizer.vocab_size", property(lambda self: 256000))
    config = nv.NvidiaConfig(window, 1, 32, 33, 64, 4, 8, 3)
    monkeypatch.setattr(nv, "NvidiaConfig", lambda block_size: config)
    adapter = MambaEval(str(tmp_path), "cpu", str(tmp_path), {"block_size": window}, None, release.REPO)
    assert adapter.cache_budget["reference_logkv_bytes"] == reference
    assert adapter.cache_budget["extrapolation"] and adapter.tok_encode("word") == [4]
    assert adapter.loglikelihood([SimpleNamespace(args=("word", "answer"))])[0][0] < 0
    assert len(adapter.generate_until([SimpleNamespace(args=("word", {"max_gen_toks": 2}))])) == 1
    assert adapter.model.position == 0
    adapter.chunk = 3
    prompt = torch.tensor([4, 5, 4, 4, 5, 4, 5, 4])
    with torch.no_grad():
        expected = adapter.model(prompt[None])
        projected = []
        hook = adapter.model.lm_head.register_forward_pre_hook(lambda _, args: projected.append(args[0].size(1)))
        for first, lengths in [(7, [1]), (4, [2, 2]), (8, [])]:
            adapter.model.reset_cache()
            projected.clear()
            actual = adapter._forward(prompt, 0, first)
            assert projected == lengths and adapter.model.position == len(prompt)
            torch.testing.assert_close(actual, expected[:, first:], atol=.01, rtol=.01)
        hook.remove()
    stamps = release.file_stamps(tmp_path)
    (tmp_path / "tokenizer.json").write_text("tampered")
    with pytest.raises(ValueError, match="SHA256"):
        release.verify(tmp_path)
    monkeypatch.setenv("NVIDIA_VERIFIED_FILES", json.dumps(stamps))
    with pytest.raises(ValueError, match="changed after launch"):
        release.verify(tmp_path)
