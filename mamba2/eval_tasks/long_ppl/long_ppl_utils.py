"""Long-document perplexity at 32K through 1M, including curves on a shared long-document selection.

Each document is cut to L tokens; the last TAIL tokens are scored given the L - TAIL before them, so the
number says how well the model predicts text once most of its context is far behind it (in LogKV,
compressed). 32K / 64K / 128K share their documents: only documents of at least LONGEST (131072) tokens
are taken, in file order, so the three differ only in how much context precedes the same kind of tail.
256K takes its own documents, of at least 262144 tokens (LONGEST_256K), so that the shorter lengths keep
the documents (and caches) they had; its numbers compare methods at 256K, not lengths.
512K and 1M both select documents of at least 1048576 tokens into the same independent cache.
Their book curves also share that selection, using min_length in the task YAML; older curves keep 256K books.

The group long_ppl_books_<L> reads another source, LONG_PPL_BOOKS (books of at least 262144 tokens, e.g.
PG19's train set, whose test set holds only 4 such books): its tasks long_ppl_books_<L>_8k, _16k, ... _<L> take
the same first LONG_PPL_DOCS books and score the last TAIL tokens of each book cut to 8K, 16K, ... up to L. A
point is the loss at that position with everything before it in context, so the curve shows how prediction
changes as more of the context lies far behind (in LogKV, compressed); each point costs one forward of its
length. The group's length names the configuration (its YaRN factor), so each configuration's curve keeps
its own columns, and one task per point keeps lm-eval's --limit counting books.

Data: LONG_PPL_DATA, a .parquet / .jsonl file or a directory of them (text in a "text", "content" or
"code" column), e.g. held-out ProLong shards. LONG_PPL_DOCS caps the documents (default 100);
LONG_PPL_CONCAT=1 joins consecutive rows of a file into one document when the rows are pieces of
longer texts. Read existing selections under LONG_PPL_CACHE (default $HF_HOME/logkv_long_ppl or
~/.cache/logkv_long_ppl) without modifying them. Curve points share a compact, job-local selection.
"""
from __future__ import annotations

from array import array
import errno
from functools import partial
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

import datasets

from eval_tasks.long_ppl.mapped_rows import mapped_rows
from nvidia_bpe import is_nvidia_bpe, nvidia_bpe_chunks

LONGEST = 131072
LONGEST_256K = 262144
LONGEST_1M = 1048576
TAIL = 4096
COLUMNS = ("text", "content", "code")


def _missing(path: Path) -> str:
    """What this node sees of a LONG_PPL_DATA that is not there: a dangling link, or its nearest folder."""
    if path.is_symlink():
        return f"a symlink to {os.readlink(path)!r}, which is missing"
    parent = path.parent
    while not parent.is_dir() and parent != parent.parent:
        parent = parent.parent
    try:
        names = sorted(p.name for p in parent.iterdir())
    except OSError as error:
        names = [f"<unreadable: {error}>"]
    return (f"the nearest existing folder is {str(parent)!r}, holding {names[:10]}"
            + (f" and {len(names) - 10} more" if len(names) > 10 else "")
            + "; a bucket path written from another machine may need syncing (warming up) to this one")


def _files(source: str) -> list[Path]:
    path = Path(source).expanduser()
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"LONG_PPL_DATA={source!r} is neither a file nor a directory: {_missing(path)}")
    return sorted([*path.rglob("*.parquet"), *path.rglob("*.jsonl")])


def _texts(path: Path):
    if path.suffix == ".parquet":
        from eval_tasks.long_ppl.input_files import open_parquet

        with open_parquet(path) as pf:
            column = next((c for c in COLUMNS if c in pf.schema_arrow.names), None)
            if column is None:
                return
            for batch in pf.iter_batches(batch_size=1, columns=[column]):
                value = batch.column(0)[0].as_py()
                if value:
                    yield str(value)
    else:
        from eval_tasks.long_ppl.input_files import resolve_input

        with open(resolve_input(path), encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                value = next((row.get(c) for c in COLUMNS if row.get(c)), None) if isinstance(row, dict) else None
                if value:
                    yield str(value)


def validate_inputs(source):
    """Check the raw files as well as the selection cache during an offline preflight."""
    from eval_tasks.long_ppl.input_files import open_parquet

    files = _files(source)
    if not files:
        raise ValueError(f"No parquet/jsonl PPL input files in {source!r}")
    for path in files:
        if path.suffix == ".parquet":
            with open_parquet(path):
                pass


def select_documents(source: str, tokenizer, count: int, concat: bool = False,
                     longest: int | None = None, progress=None) -> list[list[int]]:
    """The first ``count`` documents of at least ``longest`` (default LONGEST) tokens, cut to it."""
    return list(_select(source, tokenizer, count, concat, longest or LONGEST, progress))


def _select(source, tokenizer, count, concat, longest, progress):
    split_nvidia = is_nvidia_bpe(tokenizer)
    found = 0
    report = progress if progress is not None else lambda message: None
    for path in _files(source):
        report(f"PPL scan {path}: need {count} documents of >= {longest} tokens")
        pending: list[int] = []
        scanned = 0
        for scanned, text in enumerate(_texts(path), 1):
            if not concat and len(text) < longest:  # fewer characters than tokens: too short
                if scanned % 100 == 0:
                    report(f"PPL scan {path.name}: scanned {scanned} rows, selected {found}/{count}")
                continue
            report(f"PPL tokenize {path.name} row {scanned}: {len(text)} characters, "
                   f"selected {found}/{count}")
            started = time.monotonic()
            if split_nvidia:
                needed = longest - len(pending)
                ids = []
                for piece in nvidia_bpe_chunks(text):
                    ids.extend(tokenizer(piece, add_special_tokens=False)["input_ids"][:needed - len(ids)])
                    if len(ids) == needed:
                        break
                total = f">={needed}" if len(ids) == needed else len(ids)
            else:
                ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                total = len(ids)
            report(f"PPL tokenized {path.name} row {scanned}: {total} tokens "
                   f"in {time.monotonic() - started:.1f}s (need >= {longest})")
            if concat:
                pending += ids
                if len(pending) < longest:
                    continue
                ids, pending = pending, []
            if len(ids) >= longest:
                found += 1
                yield ids[:longest]
                report(f"PPL selected {found}/{count} documents")
                if found >= count:
                    return
        report(f"PPL finished {path.name}: scanned {scanned} rows, selected {found}/{count}")


def cache_dir() -> Path:
    default = os.path.join(os.environ["HF_HOME"], "logkv_long_ppl") if os.environ.get("HF_HOME") else "~/.cache/logkv_long_ppl"
    return Path(os.environ.get("LONG_PPL_CACHE") or default).expanduser()


def cache_key(source: str, tokenizer_name: str, count: int, concat: bool, longest: int | None = None) -> str:
    """The documents depend on the data, the tokenizer's files (not the path it was named by: eval.sh names
    the checkpoint, a warm-up may name the base model), the count, the concat flag and the minimum length
    (LONGEST by default, which keeps the keys of the caches written before 256K)."""
    digest = hashlib.sha256()
    folder = Path(tokenizer_name).expanduser()
    files = [folder / n for n in ("tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt")]
    files = [f for f in files if f.is_file()]
    for f in files:
        digest.update(f.read_bytes())
    if not files:
        digest.update(tokenizer_name.encode())
    digest.update(json.dumps([os.path.abspath(os.path.expanduser(source)), count, concat,
                              longest or LONGEST]).encode())
    return digest.hexdigest()[:16]


def _tokenizer(kwargs):
    from transformers import AutoTokenizer

    name = kwargs.get("tokenizer") or kwargs.get("pretrained")
    if not name:
        raise ValueError("long_ppl needs the tokenizer: metadata 'tokenizer' or 'pretrained' (eval.sh passes it)")
    return name, AutoTokenizer.from_pretrained(name, trust_remote_code=True)


def _legacy_rows(path, longest):
    """The shared JSON is an array of flat integer arrays. Parse one inner array at a time."""
    with path.open("rb") as stream:
        chunks = iter(lambda: stream.read(1024 * 1024), b"")
        buf = bytearray()
        separator = b"["
        for chunk in chunks:
            buf.extend(chunk)
            while (end := buf.find(b"]")) >= 0:
                row = buf[:end].lstrip()
                del buf[:end + 1]
                if not row and separator == b",":
                    if buf.strip() or any(part.strip() for part in chunks):
                        raise ValueError("trailing data in PPL selection")
                    return
                if not row.startswith(separator):
                    raise ValueError("invalid PPL selection delimiter")
                yield json.loads(row[1:] + b"]")
                separator = b","
            # A missing inner ']' must not turn a damaged file into an unbounded buffer.
            if len(buf) > 16 * longest + 1024:
                raise ValueError("oversized PPL selection row")
    raise ValueError("incomplete PPL selection")


def _validated(docs, count, longest):
    total = 0
    for ids in docs:
        total += 1
        if (total > count or not isinstance(ids, list) or len(ids) != longest
                or any(type(i) is not int for i in ids)):
            raise ValueError("invalid PPL document count, length or token type")
        ids = array("I", ids)
        yield ids
    if not total:
        raise ValueError(f"No PPL document of {longest} tokens or more. If rows are pieces of longer "
                         "texts, set LONG_PPL_CONCAT=1")


def _pack(path, docs, count, longest):
    # The archive publishes only after the last document is validated. ZIP_STORED adds a CRC per row.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with zipfile.ZipFile(staged, "w") as archive:
            for index, ids in enumerate(_validated(docs, count, longest)):
                archive.writestr(str(index), ids.tobytes())
        os.replace(staged, path)


def _rows(source, name, tokenizer, longest, length, progress=None):
    count = int(os.environ.get("LONG_PPL_DOCS", "100"))
    concat = os.environ.get("LONG_PPL_CONCAT", "0") == "1"
    key = cache_key(source, name, count, concat, longest)
    legacy = cache_dir() / f"{key}.json"
    scratch = os.getenv("BASELINE_PPL_SCRATCH") or datasets.fingerprint.get_temporary_cache_files_directory()
    compact = Path(scratch) / f"{key}.zip"
    if not compact.is_file():
        select = partial(_select, source, tokenizer, count, concat, longest, progress)
        choices = [partial(_legacy_rows, legacy, longest), select] if legacy.is_file() else [select]
        for load in choices:
            try:
                _pack(compact, load(), count, longest)
                break
            except (ValueError, OverflowError, OSError) as error:
                if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT, errno.EROFS):
                    warnings.warn(f"Cannot cache PPL selection under {scratch}: {error}. Streaming directly.",
                                  RuntimeWarning)
                    for ids in _validated(load(), count, longest):
                        yield ids[:length]
                    return
                if load is select:
                    raise
                warnings.warn(f"Invalid PPL selection {legacy}: {error}. Reselecting from {source}.", RuntimeWarning)
    with zipfile.ZipFile(compact) as archive:
        if not 0 < len(archive.infolist()) <= count:
            raise ValueError(f"Invalid PPL document count in {compact}")
        for index, entry in enumerate(archive.infolist()):
            ids = array("I")
            if entry.filename != str(index) or entry.file_size != longest * ids.itemsize:
                raise ValueError(f"Invalid PPL document {index} in {compact}")
            ids.frombytes(archive.read(entry)[:length * ids.itemsize])
            yield ids


def _source(env):
    source = os.environ.get(env)
    if not source:
        raise ValueError(f"long_ppl needs {env} (a .parquet / .jsonl file or a directory, e.g. held-out "
                         f"ProLong shards; eval.sh exports the YAML's {env.lower()})")
    return source


def _write_selection_cache(cache: Path, docs) -> int:
    """Stage outside the bucket; optional publication never uses shared PID-only temp names."""
    total = 0
    reading = False
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="logkv-ppl-", suffix=".json") as tmp:
            tmp.write("[")
            reading = True
            for total, ids in enumerate(docs, 1):
                reading = False
                if total > 1:
                    tmp.write(", ")
                tmp.write(json.dumps(ids.tolist()))
                reading = True
            reading = False
            tmp.write("]")
            tmp.flush()
            # mkdir success need not make a bucket directory immediately visible to open() on this node.
            for attempt in range(3):
                try:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(tmp.name, cache)  # ordinary files; no bucket rename or symlink required
                    return total
                except FileNotFoundError:
                    if attempt == 2:
                        raise
                    time.sleep(0.2 * (attempt + 1))
    except OSError as error:
        if reading:
            raise
        warnings.warn(
            f"PPL selection cache could not be saved to {cache}: {error}. "
            "Continuing with the selected documents; set LONG_PPL_CACHE to a writable node-local directory "
            "to reuse them across curve points.", RuntimeWarning, stacklevel=2,
        )
        return total + sum(1 for _ in docs)


def prepare_selection(kwargs, longest=None, env="LONG_PPL_DATA", progress=None):
    """Offline preparation counts rows and publishes missing JSON selections one row at a time."""
    source, longest = _source(env), longest or LONGEST
    name, tokenizer = _tokenizer(kwargs)
    count = int(os.environ.get("LONG_PPL_DOCS", "100"))
    concat = os.environ.get("LONG_PPL_CONCAT", "0") == "1"
    legacy = cache_dir() / (cache_key(source, name, count, concat, longest) + ".json")
    docs = _rows(source, name, tokenizer, longest, longest, progress)
    if legacy.is_file():
        return sum(1 for _ in docs)
    return _write_selection_cache(legacy, docs)


def _decoded_rows(length, kwargs, longest, env):
    name, tokenizer = _tokenizer(kwargs)
    for ids in _rows(_source(env), name, tokenizer, longest or LONGEST, length):
        context, tail = ids[:length - TAIL], ids[length - TAIL:length]
        continuation = tokenizer.decode(tail.tolist())
        # eval.py encodes the continuation on its own: count the tokens it scores.
        scored = len(tokenizer(continuation, add_special_tokens=False)["input_ids"])
        yield dict(context=tokenizer.decode(context.tolist()), continuation=continuation, length=length,
                   tail_tokens=scored, tail_bytes=len(continuation.encode("utf-8")))


def build(length: int, kwargs, longest: int | None = None, env: str = "LONG_PPL_DATA") -> dict:
    return {"test": mapped_rows(_decoded_rows(length, kwargs, longest, env))}


def long_ppl_32k(**kwargs):
    return build(32768, kwargs)


def long_ppl_64k(**kwargs):
    return build(65536, kwargs)


def long_ppl_128k(**kwargs):
    return build(131072, kwargs)


def long_ppl_256k(**kwargs):
    return build(262144, kwargs, longest=LONGEST_256K)


def long_ppl_512k(**kwargs):
    return build(524288, kwargs, longest=LONGEST_1M)


def long_ppl_1m(**kwargs):
    return build(1048576, kwargs, longest=LONGEST_1M)


def book_points(length: int) -> list[int]:
    """8K, 16K, ... up to ``length``: the points of long_ppl_books_<length>'s curve."""
    points, n = [], 8192
    while n <= length:
        points.append(n)
        n *= 2
    return points


def long_ppl_books(**kwargs):
    """long_ppl_books_<L>_<point>: the books cut to ``point`` (dataset_kwargs), their last TAIL tokens scored."""
    return build(int(kwargs["point"]), kwargs, longest=int(kwargs.get("min_length", LONGEST_256K)),
                 env="LONG_PPL_BOOKS")


def process_results(doc, results):
    loglikelihood = results[0][0] if isinstance(results[0], (tuple, list)) else results[0]
    return {"ppl": (loglikelihood, doc["tail_tokens"]), "bits_per_byte": (loglikelihood, doc["tail_bytes"])}


def perplexity(items) -> float:
    """exp of the mean negative log-likelihood per tail token, over all documents."""
    return math.exp(-sum(ll for ll, _ in items) / max(sum(n for _, n in items), 1))


def bits_per_byte(items) -> float:
    return -sum(ll for ll, _ in items) / max(sum(n for _, n in items), 1) / math.log(2)
