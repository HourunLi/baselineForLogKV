"""A question must never change the cache of an already tokenized document."""
from types import SimpleNamespace

import pytest
import torch

from kvbench import adapter, method
from kvbench._vendor.niahlogkv import eval as reference
from kvbench._vendor.niahlogkv.litgpt import Config, GPT


def tiny_lm():
    cfg = Config(name="tiny", n_layer=3, n_query_groups=1, n_head=2, head_size=128, n_embd=256,
                 norm_qk=True, rotary_percentage=1., norm_class_name="RMSNorm", parallel_residual=False,
                 mlp_class_name="LLaMAMLP", intermediate_size=384, bias=False, block_size=4096,
                 vocab_size=64, padded_vocab_size=64)
    reserve = 2048
    target = 3 * (reserve + 128) * 512
    row = dict(turn_reserve=32, kv_budget_bytes=target, suffix_reserve=reserve,
               cache_plan=method.plan(4096, target, 3, 1, 128, reserve))
    namespace = SimpleNamespace(LogKVLM=reference.LogKVLM)
    adapter.install_backend(namespace, row, {})
    lm = namespace.LogKVLM.__new__(namespace.LogKVLM)
    lm.config = cfg
    lm.model = GPT(cfg).bfloat16().eval()
    lm._device = "cpu"
    lm._eval_cache_ready = False
    lm._prefill_chunk = lambda: 96
    return lm


def document(lm):
    tensors = []
    for layer in lm.layers:
        c, n = layer.cache, layer.document_kept
        tensors.extend([c.k[:, :, :n].clone(), c.v[:, :, :n].clone()])
        if hasattr(c, "scores"):
            tensors.append(c.scores[..., :n].clone())
    return tensors


@torch.inference_mode()
@pytest.mark.parametrize("question_first", [False, True])
def test_question_swap_freezes_document_and_scores(question_first):
    torch.manual_seed(2026)
    lm = tiny_lm()
    context = torch.randint(3, 63, (320,))
    saved = None
    predictions = []
    for n in [3, 11]:
        lm._set_eval_cache()
        lm.prefix_tokens = n if question_first else 0
        lm.suffix_tokens = n
        tokens = torch.cat((torch.full((lm.prefix_tokens,), n), context, torch.full((n,), n)))
        predictions.append(lm._forward(tokens, 0, len(tokens) - 1))
        assert all(layer.document_tokens == 320 and layer.document_kept < 320 for layer in lm.layers)
        after = document(lm)
        if saved is None:
            saved = after
        assert all(torch.equal(a, b) for a, b in zip(saved, after, strict=True))
        lm._forward(torch.arange(5), len(tokens), 4)
        assert all(torch.equal(a, b) for a, b in zip(saved, document(lm), strict=True))
        record = adapter.snapshot(lm.model, len(tokens) + 5)
        assert record["document_tokens"] == 320 and record["first_compressed_read"] < 320
        assert record["appended_tokens"] == lm.prefix_tokens + n + 5
    assert not torch.equal(*predictions)


@torch.inference_mode()
def test_split_keeps_dense_causal_logits_before_eviction():
    torch.manual_seed(23)
    lm = tiny_lm()
    tokens = torch.randint(3, 63, (48,))
    expected = lm.model(tokens[None])[:, -1:]
    lm._set_eval_cache()
    lm.prefix_tokens = 0
    lm.suffix_tokens = 10
    got = lm._forward(tokens, 0, len(tokens) - 1)
    torch.testing.assert_close(got.float(), expected.float(), atol=0.025, rtol=0.025)
    assert not any(layer.first_compressed_read is not None for layer in lm.layers)
    with pytest.raises(ValueError, match="exceeds"):
        lm._forward(torch.ones(2200, dtype=torch.long), len(tokens), 2199)


@torch.inference_mode()
def test_cache_only_chunks_match_full_last_layer():
    torch.manual_seed(173)
    lm = tiny_lm()
    last = lm.model.transformer.h[-1]
    tokens = torch.randint(3, 63, (337,))
    calls = []
    hook = last.mlp.register_forward_hook(lambda *args: calls.append(1))

    def run(all_logits):
        lm._set_eval_cache()
        for start in range(0, 320, 96):
            end = min(start + 96, 320)
            pred = lm.model(tokens[None, start:end], input_pos=torch.arange(start, end),
                            input_pos_maxp1=end, lm_head_start=0 if all_logits else end - start)
            assert pred.size(1) == (end - start if all_logits else 0)
        for layer in lm.layers:
            layer.freeze()
        logits = lm._forward(tokens[320:], 320, 0)
        return [logits, *document(lm)], adapter.snapshot(lm.model, len(tokens))

    full, stats = run(True)
    assert len(calls) == 5
    calls.clear()
    fast, fast_stats = run(False)
    hook.remove()
    assert len(calls) == 1
    assert stats == fast_stats
    assert all(torch.equal(a, b) for a, b in zip(full, fast, strict=True))
