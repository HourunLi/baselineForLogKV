"""The full sample log, hashes, labels, filters and metrics must survive lazy reads."""
from contextlib import nullcontext
import json

import datasets
import pytest
from lm_eval import evaluator
from lm_eval.api.model import LM
from lm_eval.api.task import ConfigurableTask

from lla_bench.host_memory import bounded_harness, _Row


class Echo(LM):
    def generate_until(self, requests):
        return [req.doc["target"] for req in requests]

    def loglikelihood(self, requests):
        return [(float(req.args[1].strip() == "A"), False) for req in requests]

    def loglikelihood_rolling(self, requests):
        raise AssertionError("No rolling tasks in this suite")


def run(bounded):
    rows = [dict(input=f"  text-{i} 文\n" + " abc" * 1024 + "  ", target=f"word{i}", label=i % 4)
            for i in range(9)]

    def data(**kwargs):
        return {"test": datasets.Dataset.from_list(rows)}

    def score(doc, results):
        return {"acc": float(results[0] == doc["target"])}

    def task(name, **options):
        return ConfigurableTask(config=dict(task=name, dataset_path="", custom_dataset=data, test_split="test",
                                            metric_list=[dict(metric="acc", aggregation="mean", higher_is_better=True)],
                                            **options))

    with bounded_harness() if bounded else nullcontext():
        choices = task("choices", output_type="multiple_choice", doc_to_text="Head {{input}} options:",
                       doc_to_choice=list("ABCD"), doc_to_target="label")
        gen = task("questions", output_type="generate_until", doc_to_text="{{input.strip()}}\nWho?",
                   doc_to_target="{{target}}", process_results=score, num_fewshot=2,
                   fewshot_config=dict(sampler="first_n", samples=rows[:2]))
        # A prompt that cannot be reconstructed by splicing an original field.
        other = task("offset", output_type="generate_until", doc_to_text="Find {{label}}",
                     doc_to_target="{{target}}", process_results=score)
        if bounded:
            assert not choices.sampler.df and len(gen.sampler.df) == 2
        tasks = dict(choices=choices, questions=gen, offset=other)
        for obj in tasks.values():
            obj.set_fewshot_seed(123)
        results = evaluator.evaluate(lm=Echo(), task_dict=tasks, limit=7, bootstrap_iters=0, log_samples=True)
        if bounded:
            assert all(len(vars(req)["tail"]) == 1 for req in choices.instances)
            assert choices.instances[0].row is choices.instances[3].row
            assert _Row.read.cache_info().currsize == 1
        result = {k: results[k] for k in ("samples", "results", "n-samples")}
        first = json.dumps(result, ensure_ascii=False, indent=2)
        assert first == json.dumps(result, ensure_ascii=False, indent=2)
        return first


def test_harness_keeps_complete_logs_and_metrics():
    before = run(False)
    assert run(True) == before
    assert len(json.loads(before)["samples"]["choices"]) == 7
    assert _Row.read.cache_info().currsize == 0


def test_task_hooks_restored_after_failure():
    original = evaluator.get_task_list, ConfigurableTask.fewshot_docs
    with pytest.raises(OSError, match="interrupted"):
        with bounded_harness():
            raise OSError("interrupted")
    assert (evaluator.get_task_list, ConfigurableTask.fewshot_docs) == original

def test_worker_spools_one_packet_at_a_time_and_closes_scratch():
    from unittest.mock import patch
    from lla_bench.host_memory import WorkerShard

    packets = iter([["x" * (9 << 20)], ["second"], None])

    def receive(out, **kwargs):
        out[0] = next(packets)

    with patch("torch.distributed.recv_object_list", receive):
        shard = WorkerShard(None)
        assert len(shard) == 2 and shard.stream._rolled
        assert [len(text) for text in shard] == [9 << 20, 6]
        assert shard.stream.closed
