"""Document spans in the unmodified long-evaluation prompts, before window truncation."""

import re

import numpy as np

from ._vendor.niahlogkv.long_eval_plan import RULER


def _ruler_end(task, doc, text):
    prompt, prefix = doc["input"], doc["gen_prefix"].strip()
    if not text.startswith(prompt) or text[len(prompt):].strip() != prefix:
        raise ValueError(f"{task}: expected RULER input followed by its answer prefix")
    # remove_newline_tab in the reference generator and the 512K/1M extension.
    newline = "\n" if "\n" in prompt else " "
    if task.startswith("niah_"):
        # The same target is present twice: in the final question and the answer prefix.
        plural = prefix.endswith(" are")
        stem = prefix.removeprefix("The ").rsplit(" ", 1)[0]
        question = newline + ("What are all the " if plural else "What is the ") + stem + "?"
        if not stem.startswith("special magic ") or not prompt.endswith(question):
            raise ValueError(f"{task}: NIAH question does not match its answer prefix")
        return len(prompt) - len(question)
    if task.startswith("ruler_qa_"):
        marker = ("\n\nAnswer the question based on the given documents. Only give me the answer "
                  "and do not output any other words.\n\nQuestion: ")
    else:
        marker = {
            "ruler_vt": "\nQuestion: Find all variables that are assigned the value ",
            "ruler_cwe": "\nQuestion: What are the 10 most common words ",
            "ruler_fwe": "\nQuestion: Do not provide any explanation.",
        }[task]
    if newline == " ":
        marker = marker.replace("\n\n", " ").replace("\n", " ")
    return prompt.rfind(marker)  # VT can contain a worked example before the actual document.


def _span(task, doc, text):
    if task in RULER or task.startswith(("niah_single_", "niah_multi")):
        return 0, _ruler_end(task, doc, text), "ruler"
    elif re.fullmatch(r"babilong_qa[1-5]_(?:32k|64k|128k|256k|512k|1m)", task):
        # Preserve the standard description and both fixed demonstrations.
        question = "\n" + doc["question"].strip()
        end = len(text) - len(question)
        if text.endswith(question) and text.endswith(doc["input"].strip(), 0, end):
            return 0, end, "babilong"
    elif task.startswith("longbench_"):
        # LongBench v1 templates place the unmodified context before the question or generation cue.
        context = doc["context"]
        start = text.find(context)
        if context and start >= 0 and start + len(context) < len(text):
            return 0, start + len(context), "longbench"
    elif task == "boolq":
        passage = doc["passage"]
        if text.startswith(passage) and text.startswith("\nQuestion: ", len(passage)):
            return 0, len(passage), "boolq"
    elif task.startswith("longbench2_"):
        intro = "Please read the following text and answer the question below.\n\n<text>\n"
        end = len(intro) + len(doc["context"])
        if (text.startswith(intro) and text.startswith(doc["context"], len(intro))
                and text.startswith("\n</text>\n\nWhat is the correct answer to this question: ", end)):
            return 0, end, "longbench2"
    elif task.startswith("infinitebench_"):
        from ._vendor.niahlogkv.eval_tasks.infinitebench import infinitebench_utils as ib

        # Reuse the official prompt builder. Middle truncation changes only the context.
        name = doc["task"]
        if name in ib.TASKS and task == f"infinitebench_{name}_{doc['length']}":
            sample = ib.sample(doc)
            sample["context"] = "\0"
            intro, suffix = ib.prompt_of(name, sample).split("\0")
            if text.startswith(intro) and text.endswith(suffix):
                start = len(intro) if name == "math_find" else 0
                return start, len(text) - len(suffix), f"infinitebench_{name}"
    elif task.startswith("long_ppl_"):
        if text == doc["context"]:
            return 0, len(text), "long_ppl"
    else:
        return 0, len(text), "last_token"
    raise ValueError(f"{task}: cannot identify the document in this query-agnostic prompt")


def encode(lm, req, text):
    """Return full prompt IDs, suffix length, boundary kind and dynamic prefix length."""
    task = getattr(req, "task_name", None) or "unknown"
    start, end, kind = _span(task, getattr(req, "doc", None), text)
    if kind in ("long_ppl", "last_token"):
        # Reserve the final conditioning token when there is no separate document/question boundary.
        ids = lm.tokenizer.encode(text).numpy()
        return ids, int(len(ids) > 1), kind, 0
    if not 0 <= start < end <= len(text):
        raise ValueError(f"{task}: missing or empty document before question")
    tokens, suffix, prefix = lm.tokenizer.encode_document(text, start, end)
    return np.asarray(tokens, dtype=np.int32), suffix, kind, prefix
