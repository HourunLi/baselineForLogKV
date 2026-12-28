"""Tiny CPU requests through the niahLogKV harness and the real streaming ChunkKV model."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from .test_semanticlogkv_eval import LOGKV, checkpoint, options, words


@pytest.fixture
def lm(checkpoint, monkeypatch):
    from chunkkv._vendor.niahlogkv import eval as ref
    from chunkkv.semanticlogkv_eval import compression_snapshot, make_chunkkv_lm

    monkeypatch.setattr(ref, "cache_compression_snapshot", compression_snapshot)
    settings = options(budget=48, streaming=True, prefill_chunk_size=16, suffix_reserve=28, turn_reserve=16)
    return make_chunkkv_lm(ref, settings)(str(checkpoint), device="cpu", config_overrides={"block_size": 128},
                                          tokenizer_dir=str(checkpoint), **LOGKV)


def test_longbench2_reads_frozen_document_on_first_choice(lm, monkeypatch):
    import lm_eval
    from lm_eval.utils import apply_template

    path = Path(lm_eval.__file__).parent / "tasks/longbench2/_longbench_common_yaml"
    template = yaml.safe_load(path.read_text())["doc_to_text"]

    def choice(context, question):
        doc = dict(context=context, question=question, choices=list("1234"))
        return SimpleNamespace(task_name="longbench2_code", doc=doc, args=(apply_template(template, doc), " A"))

    frozen = []
    freeze = lm.model.freeze_document

    def capture():
        freeze()
        frozen.append([(a.positions[:a.length].clone(), a.keys[:, :, :a.length].clone(),
                        a.values[:, :, :a.length].clone()) for a in lm.model.attentions])

    monkeypatch.setattr(lm.model, "freeze_document", capture)
    first = choice(words(19), words(1))
    score, _, _ = lm.loglikelihood([first, choice(words(19), words(7)), choice(words(1), words(1))])
    a, b, short = lm.compression_metrics
    assert a["document_sha256"] == b["document_sha256"] != short["document_sha256"]
    assert a["context_len"] != b["context_len"]
    torch.testing.assert_close(frozen[0], frozen[1], rtol=0, atol=0)
    for row in (a, b):
        # Only the last 16-token block exceeds the document budget. The original
        # combined prompt would first exceed the total budget in its final block too.
        assert row["document_kept_tokens"] <= 20 < row["document_tokens"] < 32
        assert 48 < row["context_len"] < 64
        assert row["first_compressed_read_at"] == row["document_tokens"]
        assert row["first_prediction_read_compressed_history"]
        assert row["processed_tokens"] == row["context_len"]
    assert short["document_kept_tokens"] == short["document_tokens"]
    assert not short["read_compressed_history"]

    # The single scored logit must actually depend on retained V, even with no decode step.
    def erase_values():
        freeze()
        for layer in lm.model.attentions:
            layer.values[:, :, :layer.length].zero_()

    monkeypatch.setattr(lm.model, "freeze_document", erase_values)
    assert lm.loglikelihood([first])[0][0] != score[0]


@pytest.mark.parametrize("task", ["long_ppl_32k", "long_ppl_books_1m_1m"])
def test_last_conditioning_token_reads_compressed_history(lm, task):
    context = words(31)
    req = SimpleNamespace(task_name=task, doc=dict(context=context), args=(context, " " + words(4)))
    lm.loglikelihood([req])
    row, = lm.compression_metrics
    assert row["document_tokens"] == 30
    assert row["processed_tokens"] == 34
    assert row["first_prediction_read_compressed_history"]


def test_generation_and_turns_use_distinct_reserves(lm):
    sep = "<|turn|>"
    doc = dict(input=words(30), question=words(3))
    single = SimpleNamespace(task_name="babilong_qa1_32k", doc=doc,
                             args=(doc["input"] + "\n" + doc["question"], dict(max_gen_toks=2)))
    prompt = sep.join([words(38)] + [words(2, i) for i in range(4)])
    turns = SimpleNamespace(task_name="niah_turns_32k", args=(prompt, dict(turn_separator=sep, max_gen_toks=2)))
    _, answers = lm.generate_until([single, turns])
    assert len(answers.split(sep)) == 4
    for row, reserve, length in zip(lm.compression_metrics, [28, 16], [30, 38], strict=True):
        assert row["suffix_reserve"] == reserve
        assert row["document_tokens"] == length
        assert row["first_prediction_read_compressed_history"]

    # A longer interaction must fail before it can take slots from the frozen document.
    for req, limit in ((single, 26), (turns, 3)):
        req.args[1]["max_gen_toks"] = limit
        with pytest.raises(ValueError, match="reserv"):
            lm.generate_until([req])


def test_math_find_prefix_is_excluded_from_document(lm, tmp_path):
    from chunkkv._vendor.niahlogkv.eval_tasks.infinitebench import infinitebench_utils as ib

    requests = []
    for target in ("largest", "second smallest"):
        sample = dict(input=f"The {target} number of the list?", context=words(30))
        path = tmp_path / f"{target}.jsonl"
        path.write_text(json.dumps(sample))
        doc = dict(path=path, offset=0, task="math_find", length="32k")
        requests.append(SimpleNamespace(task_name="infinitebench_math_find_32k", doc=doc,
                                        args=(ib.prompt_of("math_find", sample), dict(max_gen_toks=1))))
    lm.generate_until(requests)
    a, b = lm.compression_metrics
    assert a["document_sha256"] == b["document_sha256"]
    for row in (a, b):
        assert row["document_tokens"] == 30
        assert row["first_compressed_read_at"] == 30 + row["question_prefix_tokens"] > 30
        assert row["first_prediction_read_compressed_history"]
