"""Offline equivalence of the eager lm-eval path and cold Arrow cache creation."""
import random
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from kvbench._vendor.niahlogkv.litgpt import ruler_dataset_cache as cache, ruler_patch as patch
from kvbench._vendor.niahlogkv.long_eval_plan import ruler_tasks


class Lengths(dict):
    """Exercise the actual renderers without the checkpoint or a network tokenizer."""

    def __init__(self, text, **kwargs):
        self.input_ids = range(len(text) // 3)
        super().__init__(input_ids=self.input_ids)


@pytest.fixture
def builders(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_RANK", "1")  # No import-time download of NLTK data.
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    from lm_eval.tasks.ruler import cwe_utils, fwe_utils, niah_utils, prepare_niah, qa_utils, vt_utils
    from kvbench._vendor.niahlogkv.eval_tasks.niah_turns import niah_turns_utils as turns

    # Small synthetic corpora, same lm-eval constructors, random draws and Turns transformation.
    monkeypatch.setattr(patch, "LONG_RULER_MIN", 8192)
    monkeypatch.setattr(patch, "_cwe_vocabulary", lambda path: cwe_utils.WORDS[:4096])
    monkeypatch.setattr(prepare_niah, "cached_sent_tokenize", lru_cache(1024)(lambda text: [text]))
    docs = [f"Document {i} " * 20 for i in range(256)]
    qas = [dict(context=[i], query=f"Which {i}?", outputs=[str(i)]) for i in range(4)]
    monkeypatch.setattr(qa_utils, "read_hotpotqa", lambda: (qas, docs))
    for module, name in [(prepare_niah, "generate_samples"), (qa_utils, "generate_samples"),
                         (vt_utils, "sys_vartrack_w_noise_random"), (cwe_utils, "sys_word_pair_random"),
                         (fwe_utils, "sys_kwext")]:
        proxy = SimpleNamespace(__name__=module.__name__, **{name: getattr(module, name)})
        patch._patch_long_ruler_module(proxy)
        monkeypatch.setattr(module, name, getattr(proxy, name))
    for module in (niah_utils, turns, qa_utils, cwe_utils, vt_utils, fwe_utils):
        monkeypatch.setattr(module, "get_tokenizer", lambda *args, **kwargs: Lengths)
    for module in (niah_utils, turns):
        monkeypatch.setattr(module, "generate_samples", prepare_niah.generate_samples)
        monkeypatch.setattr(module, "get_haystack", lambda type_haystack:
                            ["A sentence."] * 1024 if type_haystack == "essay"
                            else prepare_niah.get_haystack(type_haystack))
    return {**{name: getattr(niah_utils, name) for name in ruler_tasks(524288) if name.startswith("niah_")},
            "ruler_vt": vt_utils.get_vt_dataset, "ruler_cwe": cwe_utils.get_cw_dataset,
            "ruler_fwe": fwe_utils.fwe_download, "ruler_qa_hotpot": qa_utils.get_hotpotqa,
            "niah_turns_512k": turns.niah_turns_512k}


def test_long_builders_match_eager_rows_and_rng(builders, tmp_path):
    state, numpy_state = random.getstate(), np.random.get_state()
    for task in [*ruler_tasks(524288), "niah_turns_512k"]:
        kwargs = dict(tokenizer="offline", max_seq_lengths=[8192])
        builder = builders[task]
        expected = cache._build(builder, kwargs, 3)["test"]
        path = tmp_path / f"{task}.arrow"
        cache._build_file(path, builder, kwargs, 3)
        actual = cache._read(path, 3)
        assert actual.features == expected.features
        assert list(actual) == list(expected), task
        with pa.memory_map(str(path)) as source:
            assert pa.ipc.open_file(source).num_record_batches == 3
        assert random.getstate() == state
        np.testing.assert_equal(np.random.get_state(), numpy_state)


def test_previous_single_batch_cache_serves_smaller_limit(builders, tmp_path, monkeypatch):
    builder = builders["niah_single_1"]
    monkeypatch.setenv("RULER_DATASET_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("RULER_LONG_SAMPLES", "3")
    monkeypatch.delenv("RULER_DATASET_PREPARE", raising=False)
    (tmp_path / "tokenizer.json").write_text("{}")
    kwargs = dict(tokenizer=str(tmp_path), max_seq_lengths=[524288])
    expected = cache._build(builder, kwargs, 3)["test"]
    stem = cache._entry_stem("niah_single_1", 524288, 3, kwargs)
    path = tmp_path / f"{stem}-legacy.arrow"
    with pa.ipc.new_file(str(path), expected.data.schema) as writer:
        writer.write_table(expected.data.table)
    with cache.evaluation_sample_limit(1):
        load = cache.cached_builder(builder, builder.__globals__["__file__"])
        assert list(load(**kwargs)["test"]) == [expected[0]]


def test_failed_write_restores_rng_and_stream(builders, tmp_path, monkeypatch):
    state = random.getstate()
    builder = builders["niah_single_1"]
    def fail(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(pa.ipc, "new_file", fail)
        with pytest.raises(OSError, match="disk full"):
            cache._build_file(tmp_path / "broken.arrow", builder, dict(max_seq_lengths=[8192]), 3)
    assert random.getstate() == state
    assert cache._read(tmp_path / "broken.arrow", 3) is None
    assert len(cache._build(builder, dict(max_seq_lengths=[8192]), 3)["test"]) == 3


@pytest.fixture
def qwen_tokenizer():
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import Qwen2TokenizerFast

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.ByteLevel(add_prefix_space=False)])
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    return Qwen2TokenizerFast(tokenizer_object=backend)


def test_qwen_count_only_matches_full_encoding(qwen_tokenizer, monkeypatch):
    from functools import partial

    tok = qwen_tokenizer
    backend = tok.backend_tokenizer
    encode = backend.encode_batch_fast
    calls = []

    def count_only(texts, *, add_special_tokens):
        calls.append(add_special_tokens)
        return encode(texts, add_special_tokens=add_special_tokens)

    monkeypatch.setattr(backend, "encode_batch_fast", count_only)
    original = backend.to_str()
    for text in ("", "测试 a\u0301 🔋\n<|endoftext|> 23", "needle " * 4096):
        for special in (True, False):
            expected = len(tok(text, truncation=False, add_special_tokens=special, verbose=False).input_ids)
            assert patch._token_count(tok, text, add_special_tokens=special) == expected
            assert patch._token_count(partial(tok, verbose=False), text, add_special_tokens=special) == expected
    assert calls == [True, True, False, False] * 3
    assert backend.to_str() == original


@pytest.mark.parametrize("setting", ["padding", "truncation", "split", "normalizer", "partial", "override"])
def test_nonstandard_qwen_uses_original_call(qwen_tokenizer, monkeypatch, setting):
    from functools import partial
    from tokenizers import normalizers

    tok = qwen_tokenizer
    backend = tok.backend_tokenizer
    if setting == "padding":
        backend.enable_padding(length=256)
    elif setting == "truncation":
        backend.enable_truncation(max_length=1)
    elif setting == "split":
        tok.split_special_tokens = True
    elif setting == "normalizer":
        backend.normalizer = normalizers.Lowercase()
    elif setting == "partial":
        tok = partial(tok, add_special_tokens=False, verbose=False)
    else:
        monkeypatch.setattr(tok, "_call_one", lambda **kwargs: SimpleNamespace(input_ids=[10]))

    def fail(*args, **kwargs):
        pytest.fail("nonstandard tokenizer bypassed its original call")

    monkeypatch.setattr(backend, "encode_batch_fast", fail)
    text = "Testing <|endoftext|> and whitespace."
    actual = patch._token_count(tok, text)
    assert actual == len(tok(text, truncation=False).input_ids)
