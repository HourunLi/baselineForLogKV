"""Run python -m tests.smoke_eval for an isolated CPU eval with a synthetic model and one sample per task."""
import dataclasses
import json
import logging
import math
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from kvbench.budget import NAME

temp = tempfile.TemporaryDirectory(prefix="kvbench-smoke-")
work = Path(temp.name)
print(f"smoke directory {work}", flush=True)
os.environ.update(HF_HOME=str(work / "hf"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", DISABLE_MULTIPROC="1",
                  MPLCONFIGDIR=os.environ.get("MPLCONFIGDIR", str(work / "mpl")), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  EVAL_OPTIONAL_TASKS="", MKL_NUM_THREADS="1")

import torch
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers
from kvbench._vendor.niahlogkv import eval as evaluator
from kvbench._vendor.niahlogkv.litgpt import GPT, Config
from kvbench.adapter import install_backend

torch.set_num_threads(1)
torch.manual_seed(417)
logging.disable(logging.WARNING)
checkpoint, tasks, output = (work / item for item in ("model", "tasks", "out"))
for directory in checkpoint, tasks, output:
    directory.mkdir()
cfg = Config(name="smoke-qwen3", n_layer=5, n_query_groups=1, n_head=2, head_size=128, n_embd=256,
             norm_qk=True, rotary_percentage=1., norm_class_name="RMSNorm", parallel_residual=False,
             mlp_class_name="LLaMAMLP", intermediate_size=384, bias=False, block_size=33792,
             vocab_size=64, padded_vocab_size=64)
(checkpoint / "model_config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg)))
torch.save(GPT(cfg).state_dict(), checkpoint / "lit_model.pth")
symbols = ["<unk>", "<bos>", "<eos>"] + [f"w{i}" for i in range(3, 60)] + list("ABCD")
tok = Tokenizer(models.WordLevel({s: i for i, s in enumerate(symbols)}, unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.add_special_tokens(symbols[:3])
tok.save(str(checkpoint / "tokenizer.json"))
(checkpoint / "tokenizer_config.json").write_text(json.dumps(dict(
    tokenizer_class="PreTrainedTokenizer", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>")))

context = " ".join(f"w{i % 49 + 3}" for i in range(320))
sep = "<|turn|>"
turns = sep.join([context] + [f"w{j} w52 w53" for j in range(11, 15)])
names = ["long_ppl_32k", "babilong_qa1_32k", "niah_turns_32k", "longbench2_code", "infinitebench_math_find_32k"]
for name in names:
    doc = dict(prompt=turns if name == "niah_turns_32k" else context, answer="w56 w57 w58")
    if name == "long_ppl_32k":
        doc["context"] = context
    elif name == "babilong_qa1_32k":
        doc.update(input=context, question="w54 w55", prompt=context + "\nw54 w55")
    elif name == "longbench2_code":
        doc.update(context=context, question="w54 w55", choices=["w56", "w57", "w58", "w59"], answer=0)
    elif name == "infinitebench_math_find_32k":
        from kvbench._vendor.niahlogkv.eval_tasks.infinitebench import infinitebench_utils as ib
        source = work / "math_find.jsonl"
        sample = dict(context=context, input="The largest number of w55 w54")
        source.write_text(json.dumps(sample) + "\n")
        doc.update(prompt=ib.prompt_of("math_find", sample), path=str(source), offset=0, task="math_find", length="32k")
    data = tasks / f"{name}.jsonl"
    data.write_text(json.dumps(doc) + "\n")
    spec = dict(task=name, dataset_path="json", dataset_kwargs=dict(data_files={"test":str(data)}),
                test_split="test", doc_to_text="{{prompt}}", doc_to_target="{{answer}}")
    if name == "longbench2_code":
        template = yaml.safe_load((evaluator.EVAL_TASKS_DIR / "longbench2/_longbench_common_yaml").read_text())
        for key in ("doc_to_text", "doc_to_choice", "doc_to_target", "metric_list", "output_type"):
            spec[key] = template[key]
    elif name == "long_ppl_32k":
        spec.update(output_type="loglikelihood",
                    metric_list=[dict(metric="perplexity", aggregation="perplexity", higher_is_better=False)])
    else:
        generation = dict(do_sample=False, max_gen_toks=3, until=[])
        if name == "niah_turns_32k":
            generation["turn_separator"] = sep
        spec.update(output_type="generate_until", generation_kwargs=generation,
                    metric_list=[dict(metric="exact_match", aggregation="mean", higher_is_better=True)])
    (tasks / f"{name}.yaml").write_text(yaml.safe_dump(spec))

capacity = 192
budget = 5 * capacity * 4 * 128
row = dict(turn_reserve=32, kv_budget_source="test", kv_budget_bytes=budget, kv_capacity_per_layer=capacity,
           suffix_reserve=64, benchmark=",".join(names), config_overrides={"block_size":33792}, lengths=[32768])
install_backend(evaluator, row, dict(comparison_contract=None, resolved_eval=dict(stage=row)))
original = evaluator.LogKVLM.__init__


def on_cpu(self, *args, **kwargs):
    kwargs["device"] = "cpu"
    return original(self, *args, **kwargs)


os.chdir(output)
overwrite = os.getenv("EVAL_OVERWRITE") == "1"
if overwrite:
    report = output / "eval_results.json"
    artifacts = [report, output / "eval_results_cache.json",
                 *(report.with_suffix(s) for s in (".csv", ".inference_metrics.xlsx", ".kv_compression.csv"))]
    for path in artifacts:
        path.write_bytes(b"previous")
with (
    patch.object(evaluator, "EVAL_TASKS_DIR", tasks),
    patch.object(evaluator, "_check_task_data"),  # All five tasks have local synthetic JSONL data.
    patch.object(torch.cuda, "set_device"),
    patch.object(evaluator.LogKVLM, "__init__", on_cpu),
):
    evaluator.main(checkpoint_dir=str(checkpoint), tokenizer_dir=str(checkpoint), arch_name="Qwen/Qwen3-8B-Base",
                   benchmark=row["benchmark"], config_overrides=row["config_overrides"], limit=1,
                   output_path=str(output), log_kv_alpha_exact_tokens=0, log_kv_gamma_cue_tokens=0)

if overwrite:
    assert all(path.read_bytes() not in (b"", b"previous") for path in artifacts)
    assert not list(output.glob("eval_results_[0-9]*"))
else:
    report, = output.glob("eval_results_[0-9]*.json")
payload = json.loads(report.read_text())
result = payload["results"]
assert set(result["results"]) == set(names)
assert all(len(result["samples"][name]) == 1 for name in names)
metrics = payload["inference_metrics"]
gen = metrics["generate_until"]
turn_metrics = [m for m in gen if m.get("request_type") == "generate_turns"]
assert [m["turn_index"] for m in turn_metrics] == [1, 2, 3, 4]
assert all(m["context_len"] == 320 and 1 <= m["generated_tokens"] <= 3 for m in turn_metrics)
assert all(x["processed_tokens"] < y["processed_tokens"] for x, y in zip(turn_metrics, turn_metrics[1:]))
assert len(metrics["loglikelihood"]) == 5 and len(gen) == 6
assert math.isfinite(result["results"]["long_ppl_32k"]["perplexity,none"])
assert any("task=babilong_qa1_32k" in m["sample_id"] and m["generated_tokens"] > 0 for m in gen)
compression = payload["kv_compression"]["samples"]
assert len(compression) == len(names) + 3
assert all(x["replay_tokens"] > x["document_tokens"] for x in compression)
coverage = payload["kv_compression"]["coverage_by_task"]
options = [x for x in compression if x["task"] == "longbench2_code"]
assert len({x["input_sha256"] for x in options}) == 4
assert all(x["shared_choices"] == 4 for x in options)
assert coverage["longbench2_code"]["requests"] == 4
assert coverage["longbench2_code"]["full_prefill_only"] == 0
assert coverage["longbench2_code"]["compressed_history"] == 4
assert coverage["long_ppl_32k"]["compressed_history"] == 1
assert coverage["niah_turns_32k"]["compressed_history"] == 1
assert all(x["read_compressed_history"] and x["first_prediction_read_compressed_history"] for x in compression)
assert all(x["first_compressed_read"] == x["document_tokens"] + x["question_prefix_tokens"] for x in compression)
assert {m["task"] for m in compression} == set(names)
assert all(len(m["input_sha256"]) == 64 and m["persistent_cache_bytes"] > 0 for m in compression)
allocation = payload["cache_budget"]
assert allocation["reference_logkv_bytes"] == budget
assert allocation["persistent_cache_bytes"] == max(m["persistent_cache_bytes"] for m in compression)
assert allocation["persistent_cache_bytes"] == budget
assert all(x["query_visibility"] == "query_agnostic" and len(x["document_sha256"]) == 64 for x in compression)
assert len({x["document_sha256"] for x in options}) == 1
assert all(x["question_suffix_tokens"] > 0 for x in options)
special, = [x for x in compression if x["isolated_question_prefix"]]
assert special["task"] == "infinitebench_math_find_32k"
assert special["document_tokens"] == 320 and special["question_prefix_tokens"] > 0
assert special["document_sha256"] == next(x["document_sha256"] for x in compression if x["task"] == "niah_turns_32k")
ppl, = [x for x in compression if x["task"] == "long_ppl_32k"]
assert ppl["document_tokens"] == 319 and ppl["question_suffix_tokens"] == 1
print("SMOKE PASS", NAME, names, "turns", len(turn_metrics), allocation["persistent_cache_bytes"])
os.chdir(work.parent)
temp.cleanup()
