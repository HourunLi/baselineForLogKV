"""Bound the text owned by lm-eval 0.4.11 on the single harness driver."""
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
from itertools import islice
import os
import pickle
from tempfile import SpooledTemporaryFile, TemporaryFile
from unittest.mock import patch


class _Row:
    """Keep the original rendering around an indexed Arrow field, once for all choices."""

    def __init__(self, dataset, doc_id, doc, text, spill):
        self.dataset, self.doc_id = dataset, doc_id
        for field in ("context", "input"):
            body = doc.get(field)
            if isinstance(body, str) and body.strip():
                # BABILong strips whitespace. PPL and Turns retain it.
                pos = text.find(body)
                if pos < 0:
                    pos = text.find(body.strip())
                    body = body.strip()
                if pos >= 0:
                    self.field = field
                    self.strip = body != doc[field]
                    self.before, self.after = text[:pos], text[pos + len(body):]
                    return
        # InfiniteBench renders a middle-truncated prompt from a source-file offset.
        # Save exactly what the harness produced without invoking the tokenizer again.
        data = text.encode("utf-8")
        self.field = None
        self.file, self.offset, self.size = spill, spill.seek(0, 2), len(data)
        spill.write(data)

    @lru_cache(maxsize=1)
    def read(self):
        doc = self.dataset[self.doc_id]
        if self.field is None:
            self.file.seek(self.offset)
            data = self.file.read(self.size)
            if len(data) != self.size:
                raise OSError("Incomplete local prompt scratch file")
            return doc, data.decode("utf-8")
        body = doc[self.field].strip() if self.strip else doc[self.field]
        return doc, self.before + body + self.after


class _Request:
    def __init__(self, instance, row):
        self.__dict__.update((k, v) for k, v in vars(instance).items() if k not in ("doc", "arguments"))
        self.row, self.tail = row, instance.args[1:]

    @property
    def doc(self):
        return self.row.read()[0]

    @property
    def arguments(self):
        return (self.row.read()[1], *self.tail)

    args = arguments


class _Samples(list):
    """json.dump visits one complete sample at a time, for both original output files."""

    def __init__(self):
        super().__init__()
        self.rows = {}

    def append(self, sample):
        row = self.rows[sample["doc_id"]]
        tails = [args[1:] for args in sample["arguments"]]
        super().append((row, tails, dict(sample, doc=None, arguments=None)))

    def __iter__(self):
        for row, tails, sample in super().__iter__():
            doc, text = row.read()
            yield dict(sample, doc=doc, arguments=[(text, *tail) for tail in tails])


def _batched_build(task, build, log, spill, **kwargs):
    # Keep the installed harness responsible for few-shot rendering, labels and metadata.
    if kwargs.get("samples") or kwargs.get("cache_requests") or (kwargs["rank"], kwargs["world_size"]) != (0, 1):
        raise ValueError("Long evaluation requires the single rank-zero driver with contiguous samples")
    iterator = iter(task.doc_iterator(rank=0, world_size=1, limit=kwargs["limit"]))
    dataset = task.eval_docs
    requests = []
    while batch := list(islice(iterator, 2)):
        with patch.object(task, "doc_iterator", lambda **_: batch):
            build(**kwargs)
        for instance in task.instances:
            doc_id = instance.doc_id
            if doc_id not in log.rows:
                log.rows[doc_id] = _Row(dataset, doc_id, instance.doc, instance.args[0], spill)
            row = log.rows[doc_id]
            if row.read()[1] != instance.args[0]:
                raise ValueError("Unexpected different prompts for choices of the same document")
            requests.append(_Request(instance, row))
    if not requests:
        raise ValueError("task.build_requests() did not find any docs!")
    task._instances = requests


def _filters(task, apply):
    # All pinned tasks use the per-request take_first filter. Its default implementation
    # unnecessarily materializes all documents even though only responses are consumed.
    if task.config.filter_list is not None:
        return apply()
    instances = task.instances
    try:
        for start in range(0, len(instances), 4):
            task._instances = instances[start:start + 4]
            apply()
    finally:
        task._instances = instances


@contextmanager
def bounded_harness():
    """Local to one simple_evaluate call. No changes to lm-eval's installation or metrics."""
    if int(os.environ.get("RANK", 0)) != 0:
        yield
        return

    from lm_eval import evaluator
    from lm_eval.api.task import ConfigurableTask

    fewshot = ConfigurableTask.fewshot_docs
    task_list = evaluator.get_task_list

    def examples(task):
        return fewshot(task) if task.config.num_fewshot else []

    def outputs(task_dict):
        items = task_list(task_dict)
        for item in items:
            task = item.task
            samples = item.logged_samples = _Samples()
            build = partial(_batched_build, task, task.build_all_requests, samples, spill)
            apply = partial(_filters, task, task.apply_filters)
            stack.enter_context(patch.object(task, "build_all_requests", build))
            stack.enter_context(patch.object(task, "apply_filters", apply))
        return items

    with ExitStack() as stack:
        spill = stack.enter_context(TemporaryFile())
        stack.enter_context(patch.object(ConfigurableTask, "fewshot_docs", examples))
        stack.enter_context(patch.object(evaluator, "get_task_list", outputs))
        try:
            yield
        finally:
            _Row.read.cache_clear()


class WorkerShard:
    """Receive before inference without keeping this rank's full text shard in RAM."""

    def __init__(self, group):
        import torch.distributed as dist

        self.stream = SpooledTemporaryFile(max_size=8 << 20)
        self.count = 0
        packet = [None]
        while True:
            dist.recv_object_list(packet, src=0, group=group)
            if packet[0] is None:
                break
            pickle.dump(packet[0], self.stream, protocol=pickle.HIGHEST_PROTOCOL)
            self.count += len(packet[0])

    def __len__(self):
        return self.count

    def __iter__(self):
        with self.stream as stream:
            stream.seek(0)
            remaining = self.count
            while remaining:
                batch = pickle.load(stream)
                remaining -= len(batch)
                yield from batch
