"""Full-vocabulary teacher KL and next-token CE with bounded projection activations."""
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def chunked_distillation_loss(hidden, weight, targets, teacher_hidden, teacher_head,
                              alpha=0.5, temperature=1.0, chunk_size=128):
    if not 0 <= alpha <= 1 or not math.isfinite(temperature) or temperature <= 0 or chunk_size < 1:
        raise ValueError("invalid distillation alpha, temperature or chunk size")
    if (hidden.shape != teacher_hidden.shape or hidden.shape[:-1] != targets.shape
            or weight.shape != teacher_head.shape):
        raise ValueError("expected aligned teacher/student hidden states, vocabulary and labels")

    def project_loss(x, w, labels, tx, tw):
        with torch.no_grad():
            t = F.linear(tx, tw).float() / temperature
            teacher_logp = F.log_softmax(t, dim=-1)
        logits = F.linear(x, w).float()
        ce = F.cross_entropy(logits, labels, reduction="sum")
        student_logp = F.log_softmax(logits / temperature, dim=-1)
        kl = F.kl_div(student_logp, teacher_logp, log_target=True, reduction="none").sum(-1)
        return (1 - alpha) * ce + alpha * temperature**2 * kl.masked_fill(labels == -100, 0).sum()

    hidden = hidden.reshape(-1, hidden.size(-1))
    teacher_hidden = teacher_hidden.detach().reshape_as(hidden)
    targets = targets.reshape(-1)
    loss = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.numel(), chunk_size):
        rows = slice(start, start + chunk_size)
        loss = loss + checkpoint(project_loss, hidden[rows], weight, targets[rows], teacher_hidden[rows],
                                 teacher_head.detach(), use_reentrant=False, preserve_rng_state=False)
    return loss / (targets != -100).sum().clamp_min(1)
