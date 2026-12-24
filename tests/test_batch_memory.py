import json
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer as HFTokenizer, models, normalizers, pre_tokenizers

from kvbench._vendor.niahlogkv import request_batches as batches
from kvbench._vendor.niahlogkv.litgpt import tokenizer as lit


@pytest.fixture
def tokenizer(tmp_path, monkeypatch):
    byte = pre_tokenizers.ByteLevel
    vocab = {c: i for i, c in enumerate(byte.alphabet())}
    vocab["Ġa"] = len(vocab)
    hf = HFTokenizer(models.BPE(vocab, [("Ġ", "a")]))
    hf.normalizer = normalizers.NFC()
    hf.pre_tokenizer = byte(add_prefix_space=False)
    hf.add_special_tokens(["<bos>", "<eos>", "<|endoftext|>"])
    hf.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(dict(
        tokenizer_class="Qwen2Tokenizer", bos_token="<bos>", eos_token="<eos>")))
    monkeypatch.setattr(lit, "_CHARS", 16)
    return lit.Tokenizer(tmp_path)


@pytest.mark.parametrize("bos", [False, True])
def test_streamed_ids_and_boundaries_match_whole_input(tokenizer, bos):
    tokenizer.use_bos = bos
    intro = ("<bos>" if not bos else "") + "你问"
    document = ("甲 black and <|endoftext|> blue a\u0301 中国\n" * 10) + "answer"
    text = intro + document + "你好? <eos>"
    edges = len(intro), len(intro) + len(document)
    expected = tokenizer.encode_document(text, *edges)
    plain = tokenizer.encode(text, bos=False, eos=True)
    # Simulate the audited tokenizer on a tiny byte-level vocabulary with the same word boundary.
    tokenizer._qwen3 = True
    encode = tokenizer.processor.encode
    pieces = []

    def track(part):
        pieces.append(part)
        return encode(part)

    tokenizer.processor = SimpleNamespace(encode=track)
    assert tokenizer.encode_document(text, *edges) == expected
    assert len(pieces) > 1 and "".join(pieces) == text
    assert all(part.startswith(" ") for part in pieces[1:])
    assert tokenizer.encode(text, bos=False, eos=True).equal(plain)
    pieces.clear()
    word = "a" * 300
    assert tokenizer.encode(word, bos=False).tolist() == encode(word).ids
    assert pieces == [word]


def test_other_tokenizers_keep_their_original_segmentation(tokenizer):
    tokenizer.processor.add_tokens(["across words"])
    text = "across words " * 30
    assert tokenizer.encode(text).tolist() == tokenizer.processor.encode(text).ids


def test_remote_arrays_free_during_dispatch_without_changing_balance(monkeypatch):
    def jobs(*_):
        for i, cost in enumerate([2, 4, 8, 6, 9, 1]):
            args = ([np.arange(cost, dtype=np.int32)], {"do_sample": i == 1}, None)
            yield batches.Job(i, "example", args, cost), 8 << 20

    monkeypatch.setattr(batches, "_jobs", jobs)
    stream = batches.request_batches(None, "generate_until", None, world=2)
    for expected in ((0, 1), (2, 3), (4, 5)):
        local, remote = next(stream)
        assert (local[0].index, remote[0].index) == expected
        sent = weakref.ref(remote[0].args[0][0])
        remote.clear()
        assert sent() is None
    assert next(stream, None) is None
