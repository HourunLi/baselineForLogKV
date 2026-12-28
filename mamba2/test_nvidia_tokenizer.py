"""Check NVIDIA's dummy prefix and space-run merges at long-input boundaries."""
import hashlib
import json

import torch
from tokenizers import Regex, Tokenizer, models, normalizers

from litgpt.tokenizer import Tokenizer as BaseTokenizer


def test_bounded_bpe_matches_whole_text(tmp_path, monkeypatch):
    from eval import NvidiaTokenizer

    vocab = {t: i for i, t in enumerate(["▁", "▁▁", "a", "▁a", "文", "🙂", "\n", "\t", "\0", "\r"])}
    processor = Tokenizer(models.BPE(vocab, [("▁", "▁"), ("▁", "a")]))
    processor.normalizer = normalizers.Sequence([
        normalizers.Prepend("▁"), normalizers.Replace(Regex(r"^▁(?=<extra_id_[0-9]{1,3}>\z)"), ""),
        normalizers.Replace(" ", "▁"),
    ])
    processor.add_tokens(["<extra_id_3>", "<extra_id_999>"])
    processor.save(str(tmp_path / "tokenizer.json"))
    tok = NvidiaTokenizer(tmp_path)
    calls = []

    def record(text):
        calls.append(len(text))
        return processor.encode(text)

    monkeypatch.setattr(tok.processor, "encode", record)
    prefix = "文🙂\n\ta" * 13107
    marker = "<extra_id_999>"
    for text, expected_calls in (
        (prefix + "a   " + prefix + " a <extra_id_3>", 2),
        (prefix + "▁  <extra_id_3> a " + prefix, 2),
        (prefix + "a " + marker + "\0\r\t\n   a", 2),
        (prefix + marker + " a \0" + marker, 2),
        (prefix + "a " + marker, 1),  # A tail consisting solely of a marker would lose its prefix.
        (prefix * 2, 1),  # No safe boundary.
    ):
        expected = BaseTokenizer.encode(tok, text)
        calls.clear()
        assert torch.equal(tok.encode(text), expected)
        assert len(calls) == expected_calls
    assert tok.encode(marker).tolist() == [vocab["▁"], tok.token_to_id(marker)]


def test_ppl_prefix_matches_whole_rows_and_stops_at_budget(tmp_path, monkeypatch):
    from transformers import PreTrainedTokenizerFast
    from eval_tasks.long_ppl import long_ppl_utils as ppl
    import nvidia_bpe

    processor = Tokenizer(models.BPE({"▁": 0, "a": 1, "文": 2, "▁a": 3}, [("▁", "a")]))
    processor.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    tok = PreTrainedTokenizerFast(tokenizer_object=processor)
    monkeypatch.setattr(PreTrainedTokenizerFast, "vocab_size", property(lambda self: 256000))
    assert not nvidia_bpe.is_nvidia_bpe(tok)  # A matching class and vocabulary size are insufficient.
    source = tmp_path / "books.jsonl"
    rows = ["文 a", "a  文 " * 50000, "文 a " * 50000]
    source.write_text("".join(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in rows))
    expected = [ppl.select_documents(str(source), tok, 2, concat, 70000) for concat in (False, True)]
    digest = hashlib.sha256(tok.backend_tokenizer.__getstate__()).hexdigest()
    monkeypatch.setattr(nvidia_bpe, "_BACKEND_SHA256", digest)
    assert nvidia_bpe.is_nvidia_bpe(tok)

    def checked_chunks(text):
        for index, piece in enumerate(nvidia_bpe.nvidia_bpe_chunks(text)):
            assert index < 2  # Both long rows fill this budget within two pieces.
            yield piece

    monkeypatch.setattr(ppl, "nvidia_bpe_chunks", checked_chunks)
    for concat, original in zip((False, True), expected):
        logs = []
        assert ppl.select_documents(str(source), tok, 2, concat, 70000, logs.append) == original
        assert sum("tokens in" in line and ": >=" in line for line in logs) == 2
    tok.backend_tokenizer.normalizer = normalizers.Lowercase()
    assert not nvidia_bpe.is_nvidia_bpe(tok)
