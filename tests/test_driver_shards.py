from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist


def _exercise_shards(rank, url):
    from lm_eval.api.instance import Instance

    from lla_bench import eval as ev

    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        lm = object.__new__(ev.NativeLM)
        lm.single_driver = True
        lm.process_group = dist.group.WORLD
        lm._truncation_counts = {}
        lm.model = SimpleNamespace(max_seq_length=8)
        lm.tokenizer = SimpleNamespace(encode=lambda text, **kw: torch.tensor([int(text)]), bos_id=0)
        lm._score_tokens = lambda ctx, cont, **kw: (float(cont[0]), True)
        seen = []

        def generate(prompt, separator, limit, sample_id):
            seen.append(sample_id)
            return prompt[:1]

        lm._generate_turns = generate

        def evaluate(model, log_samples, **kwargs):
            assert rank == 0 and log_samples
            # A scoring-only document must never be pickled for another rank.
            doc = {"local": lambda: True}
            requests = [Instance("generate_until", doc, (str(i) + "x" * (9 << 20 if i == 1 else 0),
                                 {"turn_separator": "|"}), 0, ("test", i, 1)) for i in range(5)]
            assert model.generate_until(requests) == list("01234")
            assert all(req.doc is doc for req in requests)
            assert model.loglikelihood([Instance("loglikelihood", doc, ("1", "2"), 0)]) == [(2.0, True)]
            rolling = [Instance("loglikelihood_rolling", doc, (str(i),), 0) for i in range(3)]
            assert model.loglikelihood_rolling(rolling) == [0.0, 1.0, 2.0]
            return "scored"

        with patch.object(ev.evaluator, "simple_evaluate", evaluate), patch.object(ev, "_task_manager"):
            result = ev._run_harness(lm, "test", {}, None)
        assert result == ("scored" if rank == 0 else None)
        assert seen == [f"rank{rank}|global_req{i}|task=test|doc={i}" for i in range(rank, 5, 2)]
        assert lm.all_gather_results([rank]) == ([0, 1] if rank == 0 else [])
    finally:
        dist.destroy_process_group()


def test_rank_zero_scores_once_and_workers_get_only_their_requests(tmp_path):
    pytest.importorskip("lm_eval")
    torch.multiprocessing.spawn(_exercise_shards, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
