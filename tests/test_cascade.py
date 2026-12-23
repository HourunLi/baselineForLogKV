import pytest
import torch

from kvbench.cascade import CascadeCache, _retained


def _fifo(scores, seen, width):
    """Scalar reference, one head at a time. Old entries use compact chronological order."""
    queues = [[] for _ in range(8)]
    full = 8 * width
    for index in range(len(scores)):
        item = index
        time = index + max(0, seen - full)
        for level, fifo in enumerate(queues):
            if index >= full and time > full and time % (2 ** level):
                if scores[item] >= scores[fifo[-1]]:
                    fifo[-1] = item
                break
            fifo.append(item)
            if len(fifo) <= width:
                break
            item = fifo.pop(0)
    return sum(queues[::-1], [])


@pytest.mark.parametrize("width", (1, 3, 32))
def test_pow2_competition_matches_fifo(width):
    g = torch.Generator().manual_seed(7)
    cap = 8 * width
    for seen, extra in ((0, 1), (cap, 539), (cap + 1, 1), (cap + 67, 7), (cap + 128, 4096)):
        scores = torch.randint(5, (1, 2, cap + extra), generator=g).bfloat16()
        expected = [_fifo(head, seen, width) for head in scores[0].tolist()]
        unchanged, suffix = _retained(scores, cap, 8, seen)
        for i, head in enumerate(expected):
            assert list(range(unchanged)) + suffix[0, i].tolist() == head


def test_decode_rewrites_only_the_levels_that_advance():
    scores = torch.arange(8 * 31 + 1).view(1, 1, -1)
    for step in range(248, 248 + 256):
        unchanged, suffix = _retained(scores, 248, 8, step)
        expected = _fifo(scores[0, 0].tolist(), step, 31)
        assert list(range(unchanged)) + suffix[0, 0].tolist() == expected
        if step % 2:
            assert suffix.numel() == 32


def _rotate(x, angles):
    left, right = x.chunk(2, -1)
    return x * angles.cos() + torch.cat((-right, left), -1) * angles.sin()


def test_attention_positions_scores_and_reset():
    g = torch.Generator().manual_seed(52)
    angles = torch.randn((1, 128, 4), generator=g).repeat(1, 1, 2)
    cache = CascadeCache(27, angles.cos(), angles.sin(), sinks=3)
    assert cache.allocated_bytes == 0
    history = [torch.empty(1, 2, 0, 8) for _ in range(2)]
    old_scores = torch.empty(1, 2, 0)
    count = 0
    for n in (1, 2, 21, 7, 1, 69, 1, *([1] * 18)):
        q, k, v = [torch.randn((1, h, n, 8), generator=g) for h in (4, 2, 2)]
        past = history[0].size(-2)
        length = past + n
        keys, values = [torch.cat((prev, x), -2) for prev, x in zip(history, (k, v))]
        rot = _rotate(keys, angles[:, :length]).repeat_interleave(2, 1)
        logits = _rotate(q, angles[:, past:length]) @ rot.transpose(-1, -2) / 8 ** .5
        causal = torch.ones(n, length, dtype=torch.bool).triu_(past + 1)
        p = logits.masked_fill_(causal, -torch.inf).softmax(-1)
        expected = p @ values.repeat_interleave(2, 1)
        torch.testing.assert_close(cache(q, k, v), expected)
        decay = (1 - cache.beta) * cache.beta ** torch.arange(n).flip(0)
        scores = (p * decay[:, None]).sum(-2).view(1, 2, 2, length).amax(2)[..., 3:]
        scores[..., :old_scores.size(-1)] += old_scores * cache.beta ** n
        if length > 27:
            selected = torch.tensor([[_fifo(row, count - 3, 3) for row in scores[0].tolist()]])
            scores = scores.gather(-1, selected)
            keep = torch.cat((torch.arange(3).expand(1, 2, 3), selected + 3), -1)
            keys, values = [x.gather(-2, keep[..., None].expand(-1, -1, -1, 8)) for x in (keys, values)]
        history, old_scores = [keys, values], scores
        count += n
        assert (cache.length, cache.processed_tokens) == (min(count, 27), count)
        torch.testing.assert_close(cache.keys[:, :, :cache.length], keys)
        torch.testing.assert_close(cache.values[:, :, :cache.length], values)
        torch.testing.assert_close(cache.scores[..., :scores.size(-1)], scores, atol=1e-12, rtol=1e-5)
    cache.reset()
    torch.testing.assert_close(cache(q, k, v), v.repeat_interleave(2, 1))
    assert cache.length == cache.processed_tokens == 1


def test_qwen3_bf16_bytes_and_first_call_overflow():
    cos = torch.ones(1, 93, 128)
    cache = CascadeCache(80, cos, torch.zeros_like(cos))
    x = torch.zeros(1, 8, 93, 128, dtype=torch.bfloat16)
    value = torch.arange(93).to(x.dtype).view(1, 1, 93, 1).expand_as(x)
    cache(x, x, value)
    assert cache.allocated_bytes == 8 * (80 * 512 + 16 * 2)
    torch.testing.assert_close(cache.values[..., :64, :], value[..., :64, :])
    torch.testing.assert_close(cache.values[..., -2:, :], value[..., -2:, :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA + flash-attn and Triton")
def test_cascade_cuda_gqa():
    from kvbench.cascade_flash import flash_attention

    for rows, past in ((66, 0), (13, 64), (132, 131)):
        q, k, v = [torch.randn(1, n, h, 128, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
                   for n, h in ((rows, 8), (past + rows, 2), (past + rows, 2))]
        decay = torch.linspace(0.5, 1.0, rows, device=q.device) * 1e-7
        out, mass = flash_attention(q, k, v, decay)
        logits = q.float() @ k.float().repeat_interleave(4, 1).transpose(-1, -2) / 128 ** .5
        mask = torch.ones(rows, rows + past, device=q.device, dtype=torch.bool).triu_(past + 1)
        p = logits.masked_fill_(mask, -torch.inf).softmax(-1)
        torch.testing.assert_close(mass, (p * decay[:, None]).sum(-2), rtol=1e-4, atol=1e-11)
        torch.testing.assert_close(out.float(), p @ v.float().repeat_interleave(4, 1), rtol=.02, atol=.01)

    # Strided partial-cache views in prefill, then a full cache and repeated
    # single-token updates. Zero logits make the value oracle the historical mean.
    cos = torch.ones(1, 256, 128, device="cuda", dtype=torch.bfloat16)
    cache = CascadeCache(80, cos, torch.zeros_like(cos), sinks=16)
    for count in (31, 49, 1, 1, 1, 1):
        q = cos[:, None, :count].expand(1, 8, count, 128) * 0
        k = q[:, :2]
        v = torch.randn_like(k)
        if count == 1:
            values = torch.cat((cache.values, v), dim=2)
            expected = values.float().mean(2, keepdim=True).repeat_interleave(4, 1)
        out = cache(q, k, v)
        if count == 1:
            torch.testing.assert_close(out.float(), expected, atol=.003, rtol=.01)
        torch.testing.assert_close(cache.values[:, :, cache.length-1], v[:, :, -1])
