"""Full-vocabulary teacher KL and next-token CE with bounded projection activations."""
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _chunk(x, weight, labels, tx, tw, alpha, temperature):
    if tx is not None:
        with torch.no_grad():
            t = F.linear(tx, tw).float() / temperature
            teacher_logp = F.log_softmax(t, dim=-1)
            del t
    logits = F.linear(x, weight).float()
    ce = F.cross_entropy(logits, labels, reduction="sum")
    if tx is None:
        return ce
    student_logp = F.log_softmax(logits / temperature, dim=-1)
    kl = F.kl_div(student_logp, teacher_logp, log_target=True, reduction="none").sum(-1)
    return (1 - alpha) * ce + alpha * temperature**2 * kl.masked_fill(labels == -100, 0).sum()


def _sum(hidden, weight, labels, teacher, teacher_head, alpha, temperature, size):
    loss = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, labels.numel(), size):
        rows = slice(start, start + size)
        tx = None if teacher is None else teacher[rows]
        args = (hidden[rows], weight, labels[rows], tx, teacher_head, alpha, temperature)
        if torch.is_grad_enabled():
            loss = loss + checkpoint(_chunk, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            loss = loss + _chunk(*args)
    return loss


class _BF16Projection(torch.autograd.Function):
    """Cast a full FP32 head once per pass and keep a single FP32 gradient accumulator."""

    @staticmethod
    def forward(ctx, hidden, weight, labels, teacher, teacher_head, alpha, temperature, size):
        ctx.save_for_backward(hidden, weight, labels, teacher, teacher_head)
        ctx.options = alpha, temperature, size
        return _sum(hidden, weight.bfloat16(), labels, teacher, teacher_head, alpha, temperature, size)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, scale):
        hidden, weight, labels, teacher, teacher_head = ctx.saved_tensors
        alpha, temperature, size = ctx.options
        head = weight.bfloat16().requires_grad_(True)
        dx = torch.empty_like(hidden)
        dw = None
        # Match checkpoint autograd's reverse order, with the external loss scale
        # applied before each BF16 projection backward. Never sum chunks in BF16.
        for start in reversed(range(0, labels.numel(), size)):
            rows = slice(start, start + size)
            x = hidden[rows].detach().requires_grad_(True)
            tx = None if teacher is None else teacher[rows]
            with torch.enable_grad():
                loss = _chunk(x, head, labels[rows], tx, teacher_head, alpha, temperature)
            gx, gw = torch.autograd.grad(loss, (x, head), grad_outputs=scale)
            dx[rows] = gx
            if dw is None:
                dw = gw.float()
            else:
                dw.add_(gw)
            del gw
        return dx, dw, None, None, None, None, None, None


def _project(hidden, weight, targets, chunk_size, teacher=None, teacher_head=None, alpha=0.5, temperature=1.0):
    hidden = hidden.reshape(-1, hidden.size(-1))
    targets = targets.reshape(-1)
    if teacher is not None:
        teacher = teacher.detach().reshape_as(hidden)
        teacher_head = teacher_head.detach()
    device = weight.device.type
    amp = (torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.bfloat16
           and weight.dtype == torch.float32 and hidden.dtype == torch.bfloat16
           and (teacher is None or (teacher.dtype == teacher_head.dtype == torch.bfloat16)))
    project = _BF16Projection.apply if amp else _sum
    loss = project(hidden, weight, targets, teacher, teacher_head, alpha, temperature, chunk_size)
    return loss / (targets != -100).sum().clamp_min(1)


def chunked_cross_entropy(hidden, weight, targets, chunk_size=1024):
    if hidden.shape[:-1] != targets.shape or chunk_size < 1:
        raise ValueError("invalid projection targets or chunk size")
    return _project(hidden, weight, targets, chunk_size)


def chunked_distillation_loss(hidden, weight, targets, teacher_hidden, teacher_head,
                              alpha=0.5, temperature=1.0, chunk_size=128):
    if not 0 <= alpha <= 1 or not math.isfinite(temperature) or temperature <= 0 or chunk_size < 1:
        raise ValueError("invalid distillation alpha, temperature or chunk size")
    if (hidden.shape != teacher_hidden.shape or hidden.shape[:-1] != targets.shape
            or weight.shape != teacher_head.shape):
        raise ValueError("expected aligned teacher/student hidden states, vocabulary and labels")
    return _project(hidden, weight, targets, chunk_size, teacher_hidden, teacher_head, alpha, temperature)
