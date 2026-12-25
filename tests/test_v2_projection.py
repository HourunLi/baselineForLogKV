"""Check BF16 projection against the original checkpointed, FP32-accumulating path."""
import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from lla_bench.model import _V2Output


class _HeadCasts(TorchDispatchMode):
    def __init__(self, shape):
        self.shape = shape
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (func == torch.ops.aten._to_copy.default and args[0].shape == self.shape
                and args[0].dtype == torch.float32 and kwargs.get("dtype") == torch.bfloat16):
            self.count += 1
        return func(*args, **kwargs)


def _reference(hidden, weight, labels, teacher, teacher_head, alpha, temperature):
    def project(x, w, y, tx):
        logits = F.linear(x, w).float()
        ce = F.cross_entropy(logits, y, reduction="sum")
        if tx is None:
            return ce
        with torch.no_grad():
            t = F.log_softmax(F.linear(tx, teacher_head).float() / temperature, -1)
        s = F.log_softmax(logits / temperature, -1)
        kl = F.kl_div(s, t, log_target=True, reduction="none").sum(-1)
        return (1 - alpha) * ce + alpha * temperature**2 * kl.masked_fill(y == -100, 0).sum()

    size = 512 if teacher is not None else 1024
    total = 0
    for start in range(0, labels.numel(), size):
        rows = slice(start, start + size)
        tx = teacher[rows] if teacher is not None else None
        total = total + checkpoint(project, hidden[rows], weight, labels[rows], tx,
                                   use_reentrant=False, preserve_rng_state=False)
    return total / (labels != -100).sum().clamp_min(1)


@pytest.mark.parametrize("kd", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_v2_amp_projection_matches_per_chunk_fp32_accumulation(kd, device):
    torch.manual_seed(39)
    head = _V2Output(16, 37, bias=False, device=device)
    x = torch.randn(3123, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(37, (x.size(0),), device=device)
    labels[::6] = -100
    teacher = torch.randn_like(x, requires_grad=True) if kd else None
    tw = torch.randn_like(head.weight, dtype=torch.bfloat16, requires_grad=True) if kd else None
    args = labels, teacher, tw, 0.5, 1.3
    with torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False):
        reference = _reference(x, head.weight, *args)
    expected = torch.autograd.grad(reference / 4, (x, head.weight))
    with _HeadCasts(head.weight.shape) as casts:
        with torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False):
            loss = head(x, *args)
        (loss / 4).backward()
    assert casts.count == 2
    assert head.weight.grad.dtype == torch.float32
    torch.testing.assert_close((loss, x.grad, head.weight.grad), (reference, *expected), atol=0, rtol=0)
    if kd:
        assert teacher.grad is None and tw.grad is None
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False):
        torch.testing.assert_close(head(x, *args), reference, atol=0, rtol=0)
