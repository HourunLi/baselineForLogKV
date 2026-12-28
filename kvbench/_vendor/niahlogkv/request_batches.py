"""Bounded token batches for the rank-zero lm-eval driver."""

from dataclasses import dataclass
from sys import getsizeof

from kvbench.boundary import encode


@dataclass
class Job:
    index: int
    task: str
    args: tuple
    cost: int
    count: int = 1
    sample_id: str | None = None
    suffix_tokens: int = 0
    boundary: str = "continuation"
    prefix_tokens: int = 0


def encode_prompt(tokenizer, prompt, separator):
    if not separator:
        return [tokenizer.encode(prompt).numpy()]
    context, *questions = prompt.split(separator)
    return [tokenizer.encode(context).numpy(), *(tokenizer.encode(q, bos=False).numpy() for q in questions)]


def _check_room(lm, task, question, target):
    # Fail on rank zero before sending any job whose question would be truncated.
    required = question + target
    if required >= lm.max_length:
        raise ValueError(f"{task}: question and output need {required} tokens, leaving no document")
    reserve = getattr(lm, "suffix_reserve", None)
    if question and reserve is not None and required > reserve:
        raise ValueError(f"{task}: question and output need {required} tokens, exceeding reserve {reserve}")


def _jobs(lm, kind, requests):
    limit = lm.max_length
    share_choices = hasattr(lm, "baseline_provenance")
    # Multiple options can share the untruncated prompt, even for multi-token answers.
    previous = None
    i = 0
    while i < len(requests):
        req = requests[i]
        task = getattr(req, "task_name", None) or "unknown"
        text = req.args[0]
        if kind == "loglikelihood":
            if previous != (task, text):
                ctx, suffix, boundary, prefix = encode(lm, req, text)
                previous = task, text
            # As before, continuation tokenization must not introduce a second BOS.
            cont = lm.tokenizer.encode(req.args[1], bos=False).numpy()
            count = 1
            if share_choices and len(cont) == 1:
                choices = [int(cont[0])]
                while count < 16 and i + count < len(requests):
                    other = requests[i + count]
                    if other.args[0] != text or getattr(other, "task_name", None) != getattr(req, "task_name", None):
                        break
                    option = lm.tokenizer.encode(other.args[1], bos=False)
                    if option.numel() != 1:
                        break
                    choices.append(int(option[0]))
                    count += 1
                if count > 1:
                    cont = choices
            target = 1 if count > 1 else len(cont)
            _check_room(lm, task, prefix + suffix, target)
            cost = min(limit, max(len(ctx), 1) + target)
            size = ctx.nbytes + (4 * count if count > 1 else cont.nbytes)
            yield Job(i, task, (ctx, cont), cost, count, suffix_tokens=suffix,
                      boundary=boundary, prefix_tokens=prefix), size
            i += count
            continue
        if kind == "loglikelihood_rolling":
            tokens = lm.tokenizer.encode(text, bos=False).numpy()
            windows = (len(tokens) + limit - 2) // (limit - 1)
            yield Job(i, task, (tokens,), len(tokens) + windows), tokens.nbytes
        else:
            args = req.args[1]
            sep = args.get("turn_separator")
            if sep:
                ids = encode_prompt(lm.tokenizer, text, sep)
                suffix, boundary, prefix = 0, "turn_separator", 0
            else:
                tokens, suffix, boundary, prefix = encode(lm, req, text)
                ids = [tokens]
            budget = int(args.get("max_gen_toks", args.get("max_length", lm.max_gen_toks)))
            if sep:
                interaction = sum(len(q) + budget for q in ids[1:])
                if interaction >= limit or interaction > getattr(lm, "turn_reserve", limit):
                    raise ValueError(f"{task}: Turns exceed the reserved interaction budget")
            else:
                _check_room(lm, task, prefix + suffix, budget)
            cost = min(limit, sum(map(len, ids)) + budget * (len(ids) - 1 if sep else 1))
            # Only the LogKV query detector may need the literal text on a worker.
            prompt = text if getattr(lm, "_query_line_ends", None) is not None else None
            size = sum(part.nbytes for part in ids) + (getsizeof(prompt) if prompt else 0)
            yield Job(i, task, (ids, args, prompt), cost, suffix_tokens=suffix,
                      boundary=boundary, prefix_tokens=prefix), size
        i += 1


def _balance(jobs, world, kind):
    shards, loads = [[] for _ in range(world)], [0] * world
    # Keep sampling on its original RNG stream. Place the longest other jobs first.
    def sampled(job):
        return kind == "generate_until" and job.args[1].get("do_sample", False)

    for job in sorted(jobs, key=lambda j: (not sampled(j), -j.cost)):
        rank = job.index % world if sampled(job) else min(range(world), key=loads.__getitem__)
        shards[rank].append(job)
        loads[rank] += job.cost
    # Transfer ownership to the shards. A suspended batch generator must not
    # keep sent jobs alive after the driver releases the remote shard.
    jobs.clear()
    for shard in shards:
        shard.sort(key=lambda job: job.index)
    return shards


def request_batches(lm, kind, requests, world):
    """Only compact token arrays, options and request identity travel to a worker, never req.doc."""
    # Cap untruncated token storage separately from compute cost. Send oversized jobs alone.
    jobs, size = [], 0
    for job, nbytes in _jobs(lm, kind, requests):
        if jobs and (size + nbytes > world * (8 << 20) or len(jobs) >= world * 512):
            yield _balance(jobs, world, kind)
            size = 0
        jobs.append(job)
        size += nbytes
        del job
    if jobs:
        yield _balance(jobs, world, kind)
