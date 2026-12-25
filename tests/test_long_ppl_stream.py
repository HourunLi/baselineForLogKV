"""Local PPL selections must match the shared JSON and the original scan order."""
import errno
import json
import zipfile

import pytest

pytest.importorskip("datasets")
import pyarrow as pa
import pyarrow.parquet as pq

from lla_bench.eval_tasks.long_ppl import long_ppl_utils as ppl


class Tokenizer:
    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids):
        return "".join(map(chr, ids))


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path / "books.jsonl"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("LONG_PPL_BOOKS", str(path))
    monkeypatch.setenv("LONG_PPL_DATA", str(path))
    monkeypatch.setenv("LONG_PPL_DOCS", "2")
    monkeypatch.setenv("LONG_PPL_CONCAT", "0")
    monkeypatch.setenv("LONG_PPL_CACHE", str(tmp_path))
    monkeypatch.setenv("BASELINE_PPL_SCRATCH", str(scratch))
    monkeypatch.setattr(ppl, "_tokenizer", lambda kwargs: ("tiny", Tokenizer()))
    return path


def selection(source, length):
    key = ppl.cache_key(str(source), "tiny", 2, False, length)
    return source.with_name(f"{key}.json"), source.parent / "scratch" / f"{key}.zip"


def test_legacy_curve_shares_one_private_selection_without_source(source, monkeypatch):
    # Each document crosses the 1 MiB JSON read boundary.
    size = 160_000
    docs = [[ord(ch)] * size for ch in "中文"]
    legacy, compact = selection(source, size)
    original = json.dumps(docs, indent=1)
    legacy.write_text(original)
    rows = ppl.long_ppl_books(point=8192, min_length=size)["test"].to_list()
    assert rows == [dict(context=ch * 4096, continuation=ch * 4096, length=8192,
                         tail_tokens=4096, tail_bytes=12288) for ch in "中文"]
    assert legacy.read_text() == original
    assert compact.stat().st_size < 2 * size * 4 + 1024
    monkeypatch.setattr(ppl, "_legacy_rows", lambda *args: pytest.fail("repeated JSON load"))
    rows = ppl.long_ppl_books(point=32768, min_length=size)["test"].to_list()
    assert [r["context"] for r in rows] == [ch * (32768 - 4096) for ch in "中文"]
    assert ppl.prepare_selection({}, longest=size) == 2


@pytest.mark.parametrize("corrupt", ["[[7,8,9],", "[[7,8,9]]x", "[[7,8,9],[1]]", "[[true,8,9]]", "[[-1,2,3]]"])
def test_bad_legacy_never_mixes_partial_selection_with_raw(source, corrupt):
    legacy, compact = selection(source, 3)
    legacy.write_text(corrupt)
    source.write_text('{"text":"abcx"}\n{"text":"de"}\n{"content":"xyz"}\n{"code":"qrs"}\n')
    with pytest.warns(RuntimeWarning, match="Invalid PPL selection"):
        assert ppl.prepare_selection({}, 3) == 2
        assert [ids.tolist() for ids in ppl._rows(str(source), "tiny", Tokenizer(), 3, 3)] == [list(b"abc"), list(b"xyz")]
    assert legacy.read_text() == corrupt
    assert list(compact.parent.iterdir()) == [compact]


def test_parquet_concat_order_discards_excess_at_document_and_file_boundaries(source):
    folder = source.parent
    pq.write_table(pa.table({"code": ["ab", "cdEF", "g"]}), folder / "a.parquet", row_group_size=2)
    source.write_text('{"text":"12"}\n{"text":"34"}\n')
    assert ppl.select_documents(str(folder), Tokenizer(), 2, concat=True, longest=3) == [
        list(b"abc"), list(b"123")
    ]


def test_storage_exhaustion_streams_without_partial_publication(source, monkeypatch):
    legacy, compact = selection(source, 3)
    legacy.write_text("[[7,8,9]]")

    def full(*args):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(ppl.os, "replace", full)
    with pytest.warns(RuntimeWarning, match="Streaming directly"):
        assert ppl.prepare_selection({}, 3) == 1
    assert not list(compact.parent.iterdir())


def test_invalid_compact_does_not_silently_change_selection(source):
    _, compact = selection(source, 3)
    compact.write_bytes(b"truncated")
    with pytest.raises(zipfile.BadZipFile):
        ppl.prepare_selection({}, 3)


def test_no_eligible_document_publishes_nothing(source, monkeypatch):
    source.write_text('{"text":"short"}\n')
    with pytest.raises(ValueError, match="LONG_PPL_CONCAT"):
        ppl.prepare_selection({}, 6)
    assert not list((source.parent / "scratch").iterdir())
    monkeypatch.delenv("BASELINE_PPL_SCRATCH")
    assert ppl.prepare_selection({}, 5) == 1
    assert json.loads(selection(source, 5)[0].read_text()) == [list(b"short")]


def test_preparation_does_not_publish_or_swallow_source_errors(source, monkeypatch):
    def broken(*args):
        yield [65, 66, 67]
        raise OSError("source read failed")

    monkeypatch.setattr(ppl, "_select", broken)
    with pytest.raises(OSError, match="source read failed"):
        ppl.prepare_selection({}, 3)
    cache, compact = selection(source, 3)
    assert not cache.exists() and not compact.exists()
