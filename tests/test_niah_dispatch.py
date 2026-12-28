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
            assert lm.prefix_tokens == 0
            assert lm.suffix_tokens == (0 if kw.get("request_type") == "loglikelihood_rolling" else 1)
            if choices:
                assert ctx.tolist() == [100, 1] and choices == [2, 3] and cont == [2]
            values = []
            for option in choices or [sum(cont)]:
                values.append((float(option), False))
                lm.ppl_metrics.append(dict(total_seq_len=len(cont), label=option))
                lm.compression_metrics.append(dict(label=option, document_tokens=len(ctx) - lm.suffix_tokens))
            return values if choices else values[0]

        def turns(prompt, separator, limit, sample_id, *, encoded):
            ctx, q = encoded
            assert prompt is None and ctx[0] == 100 and q.tolist() == [7]
            assert sample_id == f"rank{rank}|global_req{ctx[1]}|task=test|doc={ctx[1]}"
            lm.gen_metrics.append(dict(prompt_len=len(ctx), label=ctx[1]))
            lm.compression_metrics.append(dict(label=ctx[1], document_tokens=len(ctx)))
            return str(ctx[1])

        lm._score_tokens, lm._generate_turns = score, turns

        def driver(model, log_samples, **kwargs):
            assert rank == 0 and log_samples
            doc = {"unpicklable": lambda: None}

            def req(kind, args, i):
                return Instance(kind, doc, args, 0, ("test", i, 1))

            # Two packets, including an empty worker shard.
            jobs = [req("generate_until", (f"{i}|7", {"turn_separator": "|", "max_gen_toks": 1}), i) for i in range(1025)]
            assert model.generate_until(jobs) == list(map(str, range(1025)))
            assert all(job.doc is doc for job in jobs)
            assert [m["label"] for m in model.gen_metrics] == list(range(1025))
            data = [("1", "2"), ("1", "3"), ("1", "4 5"), ("6", "1")]
            assert model.loglikelihood([req("loglikelihood", a, i) for i, a in enumerate(data)]) == [
                (v, False) for v in (2., 3., 9., 1.)]
            # Separate and grouped hashing must identify each option independently.
            choices = [m["input_sha256"] for m in lm.compression_metrics[-4:-2]]
            assert choices[0] != choices[1]
            options = lm.compression_metrics[-4:-2]
            assert all(m["query_visibility"] == "last_token" for m in options)
            assert all(m["question_suffix_tokens"] == 1 for m in options)
            assert options[0]["document_sha256"] == options[1]["document_sha256"]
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


def test_first_prediction_coverage_and_prefix_truncation():
    from kvbench._vendor.niahlogkv import eval as ev

    lm = object.__new__(ev.LogKVLM)
    lm.prefix_tokens = 2
    assert lm._trim_prompt(list(range(10)), 6).tolist() == [0, 1, 6, 7, 8, 9]
    records = [
        dict(task="choice", context_len=6, cont_len=1, first_compressed_read=5, processed_tokens=6),
        dict(task="ppl", context_len=6, cont_len=3, first_compressed_read=6, processed_tokens=9),
        dict(task="generate", prompt_len=6, first_compressed_read=6, processed_tokens=7),
        dict(task="turns", prompt_len=6, first_turn_prompt_len=9, first_compressed_read=6, processed_tokens=18),
    ]
    counts = ev._compression_coverage(records)
    assert all(c["compressed_history"] == 1 for c in counts.values())
    assert [r["first_prediction_read_compressed_history"] for r in records] == [True, False, False, True]


def test_invalid_question_size_notifies_waiting_workers(monkeypatch):
    from kvbench._vendor.niahlogkv import eval as ev

    lm = SimpleNamespace(max_length=10, tokenizer=SimpleNamespace(encode=_encode), suffix_reserve=2,
                         process_group=None)
    monkeypatch.setattr(ev, "_world_size", lambda: 2)
    monkeypatch.setattr(ev, "_dist_ready", lambda: True)
    monkeypatch.setattr(ev, "_broadcast_obj", lambda *a, **kw: None)
    packet = []
    monkeypatch.setattr(ev.dist, "send_object_list", lambda sent, **kw: packet.extend(sent))
    jobs = [SimpleNamespace(args=("1 2 3", "4 5"))]
    with pytest.raises(ValueError, match="exceeding reserve"):
        next(ev.LogKVLM._local_batches(lm, "loglikelihood", jobs))
    monkeypatch.setattr(ev.dist, "recv_object_list", lambda received, **kw: received.__setitem__(0, packet.pop()))
    with pytest.raises(RuntimeError, match="exceeding reserve"):
        next(ev.LogKVLM._local_batches(lm, "loglikelihood", None))
