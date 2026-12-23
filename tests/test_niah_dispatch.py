from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from kvbench._vendor.niahlogkv.request_batches import request_batches


def _encode(text, bos=True):
    ids = [int(s) for s in text.split()]
    return torch.tensor(([100] if bos else []) + ids, dtype=torch.int32)


def test_balancing_and_sampling_order():
    lm = SimpleNamespace(max_length=1000, max_gen_toks=1, tokenizer=SimpleNamespace(encode=_encode))
    requests = [SimpleNamespace(args=("1 " * n, {})) for n in [1, 1, 1, 90, 1, 1, 1, 90]]
    shards, = request_batches(lm, "generate_until", requests, 2)
    assert [sum(j.cost for j in shard) for shard in shards] == [101, 101]
    for i in (0, 3, 5, 7):
        requests[i].args[1]["do_sample"] = True
    shards, = request_batches(lm, "generate_until", requests, 2)
    for rank, shard in enumerate(shards):
        assert [j.index for j in shard if j.args[1].get("do_sample")] == [[0], [3, 5, 7]][rank]


def test_payload_limit_uses_untruncated_token_bytes():
    ids = torch.empty((1 << 20) + 1, dtype=torch.int32)
    lm = SimpleNamespace(max_length=32, max_gen_toks=1, tokenizer=SimpleNamespace(encode=lambda _: ids))
    requests = [SimpleNamespace(args=("long", {})) for _ in range(2)]
    batches = list(request_batches(lm, "generate_until", requests, 1))
    assert [[job.index for job in shard] for shard, in batches] == [[0], [1]]
    assert batches[0][0][0].cost == 32


def _driver(rank, url):
    from lm_eval.api.instance import Instance
    from kvbench._vendor.niahlogkv import eval as ev

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        lm = object.__new__(ev.LogKVLM)
        lm._truncation_counts = {}
        lm.process_group = dist.group.WORLD
        lm.model = SimpleNamespace(max_seq_length=5)
        lm.tokenizer = SimpleNamespace(encode=_encode if rank == 0 else None, bos_id=100)
        lm.baseline_provenance = {"model_backend": "baseline"}
        lm.compression_metrics, lm.gen_metrics, lm.ppl_metrics = [], [], []

        def score(ctx, cont, *, choices=None, **kw):
            if choices:
                assert ctx.tolist() == [100, 1] and choices == [2, 3] and cont == [2]
            values = []
            for option in choices or [sum(cont)]:
                values.append((float(option), False))
                lm.ppl_metrics.append(dict(total_seq_len=len(cont), label=option))
                lm.compression_metrics.append(dict(label=option))
            return values if choices else values[0]

        def turns(prompt, separator, limit, sample_id, *, encoded):
            ctx, q = encoded
            assert prompt is None and ctx[0] == 100 and q.tolist() == [7]
            assert sample_id == f"rank{rank}|global_req{ctx[1]}|task=test|doc={ctx[1]}"
            lm.gen_metrics.append(dict(prompt_len=len(ctx), label=ctx[1]))
            lm.compression_metrics.append(dict(label=ctx[1]))
            return str(ctx[1])

        lm._score_tokens, lm._generate_turns = score, turns

        def driver(model, log_samples, **kwargs):
            assert rank == 0 and log_samples
            doc = {"unpicklable": lambda: None}

            def req(kind, args, i):
                return Instance(kind, doc, args, 0, ("test", i, 1))

            # Two packets, including an empty worker shard.
            jobs = [req("generate_until", (f"{i}|7", {"turn_separator": "|"}), i) for i in range(1025)]
            assert model.generate_until(jobs) == list(map(str, range(1025)))
            assert all(job.doc is doc for job in jobs)
            assert [m["label"] for m in model.gen_metrics] == list(range(1025))
            data = [("1", "2"), ("1", "3"), ("1", "4 5"), ("6", "1")]
            assert model.loglikelihood([req("loglikelihood", a, i) for i, a in enumerate(data)]) == [
                (v, False) for v in (2., 3., 9., 1.)]
            # Separate and grouped hashing must identify each option independently.
            choices = [m["input_sha256"] for m in lm.compression_metrics[-4:-2]]
            assert choices[0] != choices[1]
            assert model.loglikelihood([]) == []
            text = ["3", "1 2 3 4 5", "8"]
            assert model.loglikelihood_rolling([req("loglikelihood_rolling", (t,), i)
                                                for i, t in enumerate(text)]) == [3., 15., 8.]
            labels = [2, 3, 9, 1, 3, 10, 5, 8]
            assert [m["label"] for m in lm.ppl_metrics] == labels
            assert [m["label"] for m in lm.compression_metrics] == list(range(1025)) + labels
            return "done"

        with patch.object(ev, "_task_manager"), patch.object(ev.evaluator, "simple_evaluate", driver):
            result = ev._run_harness(lm, "test", {}, None)
        assert result == ("done" if rank == 0 else None)
        if rank:
            assert not (lm.compression_metrics or lm.gen_metrics or lm.ppl_metrics)
    finally:
        dist.destroy_process_group()


def test_rank_zero_runs_harness_and_reassembles_all_outputs(tmp_path):
    pytest.importorskip("lm_eval")
    torch.multiprocessing.spawn(_driver, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)


def test_reuse_adjacent_context_only():
    calls = []

    def encode(text, bos=True):
        if bos:
            calls.append(text)
        return _encode(text, bos)

    lm = SimpleNamespace(max_length=1024, tokenizer=SimpleNamespace(encode=encode))
    jobs = [SimpleNamespace(args=(str(i), "1 2")) for i in (4, 4, 7, 4)]
    packet, = request_batches(lm, "loglikelihood", jobs, 1)
    assert calls == ["4", "7", "4"]
    assert [j.args[0][-1] for j in packet[0]] == [4, 4, 7, 4]
