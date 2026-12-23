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
             mlp_class_name="LLaMAMLP", intermediate_size=384, bias=False, block_size=1024,
             vocab_size=64, padded_vocab_size=64)
(checkpoint / "model_config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg)))
torch.save(GPT(cfg).state_dict(), checkpoint / "lit_model.pth")
symbols = ["<unk>", "<bos>", "<eos>"] + [f"w{i}" for i in range(3, 64)]
tok = Tokenizer(models.WordLevel({s: i for i, s in enumerate(symbols)}, unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.add_special_tokens(symbols[:3])
tok.save(str(checkpoint / "tokenizer.json"))
(checkpoint / "tokenizer_config.json").write_text(json.dumps(dict(
    tokenizer_class="PreTrainedTokenizer", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>")))

context = " ".join(f"w{i % 49 + 3}" for i in range(320))
sep = "<|turn|>"
turns = sep.join([context] + [f"w{j} w52 w53" for j in range(11, 15)])
names = []
for name in ("smoke_ll", "smoke_generate", "smoke_turns", "smoke_choice"):
    if NAME.lower() == "kvzip" and name != "smoke_turns":
        continue
    names.append(name)
    doc = dict(prompt=turns if name == "smoke_turns" else context, answer="w60 w61 w62")
    data = tasks / f"{name}.jsonl"
    data.write_text(json.dumps(doc) + "\n")
    spec = dict(task=name, dataset_path="json", dataset_kwargs=dict(data_files={"test":str(data)}),
                test_split="test", doc_to_text="{{prompt}}", doc_to_target="{{answer}}")
    if name == "smoke_choice":
        spec.update(output_type="multiple_choice", doc_to_choice=["w60", "w61", "w62", "w63"],
                    doc_to_target=0, metric_list=[dict(metric="acc", aggregation="mean", higher_is_better=True)])
    elif name == "smoke_ll":
        spec.update(output_type="loglikelihood",
                    metric_list=[dict(metric="perplexity", aggregation="perplexity", higher_is_better=False)])
    else:
        generation = dict(do_sample=False, max_gen_toks=3, until=[])
        if name == "smoke_turns":
            generation["turn_separator"] = sep
        spec.update(output_type="generate_until", generation_kwargs=generation,
                    metric_list=[dict(metric="exact_match", aggregation="mean", higher_is_better=True)])
    (tasks / f"{name}.yaml").write_text(yaml.safe_dump(spec))

capacity = 192
budget = 5 * capacity * 4 * 128
if NAME.lower() == "cascadingkv":
    budget += 5 * (capacity - 64) * 2
row = dict(turn_reserve=32, kv_budget_source="test", kv_budget_bytes=budget, kv_capacity_per_layer=capacity,
           benchmark=",".join(names), config_overrides={"block_size":1024}, lengths=[1024])
install_backend(evaluator, row, dict(comparison_contract=None, resolved_eval=dict(stage=row)))
original = evaluator.LogKVLM.__init__


def on_cpu(self, *args, **kwargs):
    kwargs["device"] = "cpu"
    return original(self, *args, **kwargs)


os.chdir(output)
with patch.object(evaluator, "EVAL_TASKS_DIR", tasks), patch.object(torch.cuda, "set_device"), \
        patch.object(evaluator.LogKVLM, "__init__", on_cpu):
    evaluator.main(checkpoint_dir=str(checkpoint), tokenizer_dir=str(checkpoint), arch_name="Qwen/Qwen3-8B-Base",
                   benchmark=row["benchmark"], config_overrides=row["config_overrides"], limit=1,
                   output_path=str(output), log_kv_alpha_exact_tokens=0, log_kv_gamma_cue_tokens=0)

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
if "smoke_ll" in names:
    assert len(metrics["loglikelihood"]) == 5 and len(gen) == 5
    assert math.isfinite(result["results"]["smoke_ll"]["perplexity,none"])
    assert any("task=smoke_generate" in m["sample_id"] and m["generated_tokens"] > 0 for m in gen)
compression = payload["kv_compression"]["samples"]
assert len(compression) == len(names) + 3
coverage = payload["kv_compression"]["coverage_by_task"]
options = [x for x in compression if x["task"] == "smoke_choice"]
assert len({x["input_sha256"] for x in options}) == 4
assert all(x["shared_choices"] == 4 for x in options)
assert coverage["smoke_choice"]["full_prefill_only"] == (0 if NAME == "CascadingKV" else 4)
assert coverage["smoke_turns"]["compressed_history"] == 1
assert all("read_compressed_history" in x for x in compression)
assert {m["task"] for m in compression} == set(names)
assert all(len(m["input_sha256"]) == 64 and m["persistent_cache_bytes"] > 0 for m in compression)
allocation = payload["cache_budget"]
assert allocation["reference_logkv_bytes"] == budget
assert allocation["persistent_cache_bytes"] == max(m["persistent_cache_bytes"] for m in compression)
if NAME in ("CentroidKV", "KVzip", "CascadingKV"):
    assert allocation["persistent_cache_bytes"] == budget
print("SMOKE PASS", NAME, names, "turns", len(turn_metrics), allocation["persistent_cache_bytes"])
os.chdir(work.parent)
temp.cleanup()
