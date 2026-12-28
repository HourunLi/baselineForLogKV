"""Run the original prompt builders offline with tiny documents and a byte-level HF tokenizer."""
import json
from pathlib import Path
from types import SimpleNamespace

import lm_eval
import numpy as np
import pytest
import yaml
from lm_eval.api.task import ConfigurableTask
from lm_eval.utils import apply_template
from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers

from kvbench.boundary import encode
from kvbench._vendor.niahlogkv.eval_tasks.infinitebench import infinitebench_utils as ib
from kvbench._vendor.niahlogkv.litgpt import ruler_patch
from kvbench._vendor.niahlogkv.litgpt.tokenizer import Tokenizer
from kvbench._vendor.niahlogkv.long_eval_plan import RULER

TASKS = Path(ib.__file__).parents[1]


@pytest.fixture
def lm(tmp_path):
    byte = pre_tokenizers.ByteLevel
    tokenizer = HFTokenizer(models.BPE({c: i for i, c in enumerate(byte.alphabet())}, []))
    tokenizer.pre_tokenizer = byte(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<bos>", "<eos>"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(dict(
        tokenizer_class="Qwen2Tokenizer", bos_token="<bos>", eos_token="<eos>", add_bos_token=True)))
    return SimpleNamespace(tokenizer=Tokenizer(tmp_path))


def check(lm, task, doc, text, document, dynamic=""):
    req = SimpleNamespace(task_name=task, doc=doc)
    ids, suffix, kind, prefix = encode(lm, req, text)
    assert kind and ids.dtype == np.int32
    np.testing.assert_array_equal(ids, lm.tokenizer.encode(text).numpy())
    assert lm.tokenizer.processor.decode(ids[:prefix].tolist()) == dynamic
    assert lm.tokenizer.processor.decode(ids[prefix:len(ids)-suffix].tolist()) == document


@pytest.mark.parametrize("flat", [False, True])
def test_ruler(lm, monkeypatch, flat):
    monkeypatch.setenv("LOCAL_RANK", "1")  # lm_eval's import-time NLTK download is unnecessary here.
    from lm_eval.tasks.ruler import cwe_utils, fwe_utils, prepare_niah, qa_utils, vt_utils
    from kvbench._vendor.niahlogkv.eval_tasks.niah_cue.niah_cue_utils import TEMPLATES

    def tokenizer(text, **kwargs):
        return SimpleNamespace(input_ids=lm.tokenizer.processor.encode(text).ids)

    native = yaml.safe_load((Path(__file__).parents[1] / "configs/niah/tasks.yaml").read_text())
    for task in sorted(set(RULER + native["niah"])):
        if task.startswith("niah_"):
            # Use the actual extended renderer with small inputs. Test singular and plural rewrites.
            template = TEMPLATES.get(task.rsplit("_", 1)[-1], TEMPLATES["ruler"])
            doc, = ruler_patch._generate_long_niah(
                vars(prepare_niah), haystack="filler", TOKENIZER=tokenizer, max_seq_length=2048,
                type_haystack="repeat", type_needle_k="words", type_needle_v="words" if "_words" in task else "numbers",
                template=template, num_samples=1, tokens_to_generate=128,
                num_needle_v=4 if task == "niah_multivalue" else 1, num_needle_k=1,
                num_needle_q=4 if task == "niah_multiquery" else 1, remove_newline_tab=flat,
                random_seed=42, essay_tokens=None)
            sep = (" " if flat else "\n") + "What "
        else:
            if task == "ruler_vt":
                cfg = vt_utils.CONFIG["variable_tracking"]
            elif task.startswith("ruler_qa"):
                cfg = qa_utils.CONFIG
            else:
                cfg = (cwe_utils if task == "ruler_cwe" else fwe_utils).CONFIG
            prompt = cfg["template"].format(context="Sample text.", query="42")
            prefix = cfg["answer_prefix"].format(query="42", num_v=5).strip()
            if task == "ruler_vt":
                prompt = prompt + " " + prefix + " X Y Z\n\n" + prompt
            doc = dict(input=" ".join(prompt.split()) if flat else prompt, gen_prefix=prefix)
            if task.startswith("ruler_qa"):
                sep = (" " if flat else "\n\n") + "Answer the question"
            else:
                sep = (" " if flat else "\n") + "Question:"
        turns = ConfigurableTask.build_qa_turn(None, q=doc["input"], gen_prefix=doc["gen_prefix"],
                                               tgt_delim="\n\n" if task == "ruler_cwe" else " ")
        text = "".join(turn.to_text() for turn in turns)
        check(lm, task, doc, text, doc["input"].rpartition(sep)[0])


def test_babilong_longbench_and_ppl(lm):
    for n in range(1, 6):
        template = yaml.load((TASKS / f"babilong_long/_qa{n}_base").read_text(), Loader=yaml.BaseLoader)
        def render(row):
            return apply_template(template["doc_to_text"], row)

        examples = "".join(render(row) + " " + row["target"] + "\n\n"
                           for row in template["fewshot_config"]["samples"])
        doc = dict(input=" Alice arrived. ", question=" Who arrived? ")
        intro = template["description"] + examples
        check(lm, f"babilong_qa{n}_32k", doc, intro + render(doc), intro + "Alice arrived.")
    template = yaml.safe_load((TASKS / "longbench2/_longbench_common_yaml").read_text())
    doc = dict(context="甲\n</text>\n\nQuestion: repeated in body", question="问题", choices=list("1234"))
    text = apply_template(template["doc_to_text"], doc)
    check(lm, "longbench2_code", doc, text, text.rpartition("\n</text>")[0])
    for task in ("long_ppl_books_1m_1m", "long_ppl_32k"):
        check(lm, task, doc, doc["context"], doc["context"][:-1])


def test_infinitebench(lm, tmp_path):
    path = tmp_path / "input.jsonl"
    sample = dict(input="The largest number of 1,2,3?", context="甲\n\ncontext乙", options=list("1234"))
    path.write_text(json.dumps(sample) + "\n")
    for name in ib.TASKS:
        doc = dict(path=path, offset=0, task=name, length="32k")
        text = ib.prompt_of(name, dict(sample, context="甲乙"))  # middle of context removed
        intro = text.split("甲乙")[0]
        prefix = intro if name == "math_find" else ""
        check(lm, f"infinitebench_{name}_32k", doc, text, (intro if not prefix else "") + "甲乙", prefix)


def test_crossing_token_skipped_whitespace_and_unicode(lm):
    lm.tokenizer.processor.add_tokens(["z\nQ"])
    check(lm, "babilong_qa1_32k", dict(input="abz", question="Q?"), "abz\nQ?", "ab")
    text = "你甲乙"
    ids, suffix, prefix = lm.tokenizer.encode_document(text, 1, 2)
    assert lm.tokenizer.processor.decode(ids[prefix:-suffix]) == "甲"
    lm.tokenizer.use_bos = False
    lm.tokenizer.processor.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    ids, suffix, prefix = lm.tokenizer.encode_document("<bos>ab\nQ<eos>", 0, len("<bos>ab"))
    assert prefix == 0 and suffix == 1 and ids == lm.tokenizer.encode("<bos>ab\nQ<eos>").tolist()


def test_unrecognized_template_cannot_leak(lm):
    req = SimpleNamespace(task_name="babilong_qa1_32k", doc=dict(input="Alice", question="Who?"))
    with pytest.raises(ValueError):
        encode(lm, req, "Who?\nAlice")
    with pytest.raises(ValueError):
        encode(lm, SimpleNamespace(task_name="longbench2_code", doc={"context": "Alice"}), "Who?\nAlice")


def test_native_longbench_and_boolq(lm):
    tasks = Path(lm_eval.__file__).parent / "tasks"
    native = yaml.safe_load((Path(__file__).parents[1] / "configs/niah/tasks.yaml").read_text())
    doc = dict(context="Evidence 甲", question="Question 乙")
    for task in native["main"]:
        if task.startswith("longbench_"):
            spec = tasks / "longbench" / f"{task.removeprefix('longbench_')}.yaml"
            template = yaml.load(spec.read_text(), Loader=yaml.BaseLoader)["doc_to_text"]
            text = apply_template(template, doc)
            check(lm, task, doc, text, text.partition(doc["context"])[0] + doc["context"])
    check(lm, "boolq", {"passage": "Alice arrived."}, "Alice arrived.\nQuestion: Who?\nAnswer:", "Alice arrived.")


def test_non_document_tasks_and_short_context(lm):
    lm.tokenizer.use_bos = False
    for text in ("", "x", "Question? Answer:"):
        ids, suffix, kind, prefix = encode(lm, SimpleNamespace(), text)
        np.testing.assert_array_equal(ids, lm.tokenizer.encode(text).numpy())
        assert (suffix, kind, prefix) == (int(len(ids) > 1), "last_token", 0)


def test_streaming_boundaries_preserve_token_ids(lm, monkeypatch):
    from kvbench._vendor.niahlogkv.litgpt import tokenizer
    intro, doc, question = "prefix 问题", "甲 a long text 123 " * 20, " What?"
    text = intro + doc + question
    edges = len(intro), len(intro + doc)
    expected = lm.tokenizer.encode_document(text, *edges)
    monkeypatch.setattr(tokenizer, "_CHARS", 24)
    lm.tokenizer._qwen3 = True
    assert lm.tokenizer.encode_document(text, *edges) == expected
    assert lm.tokenizer.encode(text).tolist() == expected[0]
