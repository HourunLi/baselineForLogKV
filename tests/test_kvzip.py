import math

import pytest
import torch

from kvbench.kvzip import evict, importance, reconstruction


class Tokenizer:
    def encode(self, text, bos, eos):
        assert not bos and not eos
        return list(text.encode("ascii"))


@pytest.mark.parametrize("length", [1, 2000, 2001, 4007])
def test_independent_reconstruction_spans(length):
    tokens = torch.arange(length, dtype=torch.int32)
    flat, spans = reconstruction(tokens[None], Tokenizer())
    assert flat.dtype == tokens.dtype
    assert len(spans) == math.ceil(length / 2000)
    last_doc = last_repeat = 0
    for a, b, i, j in spans:
        assert (a, i) == (last_doc, last_repeat)
        assert b == min(length, a + 2000)
        if a:
            prefix = list(b"\n\nRepeat the part of the previous context exactly, starting with ")
            prefix += tokens[a - 8:a].tolist()
        else:
            prefix = list(b"\n\nRepeat the previous context exactly.")
        assert flat[i:j].tolist() == prefix + tokens[a:b].tolist()
        last_doc, last_repeat = b, j
    assert (last_doc, last_repeat) == (length, flat.numel())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_blocked_scoring_matches_full_causal_gqa(dtype):
    gen = torch.Generator().manual_seed(53)
    q = torch.randn(1, 273, 8, 16, generator=gen, dtype=dtype).transpose(1, 2)
    k = torch.randn(1, 530, 2, 16, generator=gen, dtype=dtype).transpose(1, 2)
    logits = q @ k.repeat_interleave(4, dim=1).transpose(-2, -1) / 4
    logits.masked_fill_(torch.ones(273, 530, dtype=torch.bool).triu(258), -torch.inf)
    expected = logits.softmax(-1)[..., :257].unflatten(1, (2, 4)).amax((-3, -2))
    actual = importance(q, k[..., :257, :], k[..., 257:, :])
    torch.testing.assert_close(actual, expected)


def test_eviction_is_per_head_chronological_and_compact():
    scores = torch.tensor([[[2., 3., 0., 1.], [0., 2., 1., 3.]]])
    k = torch.arange(4.).view(1, 1, 4, 1).expand(1, 2, 4, 1)
    selected, values = evict(k, k + 10, scores, 2)
    assert selected.squeeze(-1).tolist() == [[[0., 1.], [1., 3.]]]
    assert torch.equal(values, selected + 10)
    for x in (selected, values):
        assert x.untyped_storage().nbytes() == x.numel() * x.element_size()


def test_full_budget_copies_only_used_storage():
    k = torch.ones(1, 1, 100, 2)[..., :3, :]
    keys, values = evict(k, k, k[..., 0], 4)
    for x in (keys, values):
        assert torch.equal(x, k)
        assert x.untyped_storage().nbytes() == k.numel() * k.element_size()


def test_replay_reuses_only_constant_prefixes():
    class CountingTokenizer(Tokenizer):
        calls = 0

        def encode(self, text, bos, eos):
            self.calls += 1
            return super().encode(text, bos, eos)

    tokenizer = CountingTokenizer()
    first, _ = reconstruction(torch.arange(2002), tokenizer)
    second, _ = reconstruction(torch.arange(2002) + 1, tokenizer)
    assert tokenizer.calls == 2
    assert first[-10:].tolist() == list(range(1992, 2002))
    assert second[-10:].tolist() == list(range(1993, 2003))
    other = CountingTokenizer()
    reconstruction(torch.arange(2002), other)
    assert other.calls == 2


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_bf16_replay_preserves_scores_and_eviction_across_tile_edges(device):
    rng = torch.Generator().manual_seed(91)
    q = torch.randn(1, 515, 8, 128, generator=rng, dtype=torch.bfloat16).to(device).transpose(1, 2)
    k = torch.randn(1, 2, 1015, 128, generator=rng, dtype=torch.bfloat16).to(device)
    ctx, replay = k[:, :, :500], k[:, :, 500:]
    # Reference uses the previous per-tile broadcast, full mask, and out-of-place softmax.
    positions = torch.arange(515, device=device)
    keys = k.unsqueeze(2).transpose(-2, -1).contiguous()
    expected = k.new_zeros(1, 2, 500)
    for start in range(0, 515, 256):
        sl = slice(start, start + 256)
        logits = q.unflatten(1, (2, 4))[..., sl, :] @ keys / math.sqrt(128)
        logits[..., 500:].masked_fill_(positions[None, :] > positions[sl, None], torch.finfo(k.dtype).min)
        expected = torch.maximum(expected, logits.softmax(-1)[..., :500].amax((-3, -2)))
    actual = importance(q, ctx, replay)
    assert torch.equal(actual, expected)
    assert torch.equal(evict(ctx, ctx, actual, 117)[0], evict(ctx, ctx, expected, 117)[0])
