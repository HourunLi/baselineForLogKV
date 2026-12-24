"""Long-input datasets stay disk-backed, with the same ordered samples and scored tail."""
from array import array
import hashlib
import json
import shutil

import datasets
import pytest

from kvbench._vendor.niahlogkv.eval_tasks.babilong_long import babilong_long_utils as babi
from kvbench._vendor.niahlogkv.eval_tasks.long_ppl import long_ppl_utils as ppl


@pytest.mark.parametrize("length", [524288, 1048576])
@pytest.mark.parametrize("books", [False, True])
def test_mapped_ppl_and_books(monkeypatch, tmp_path, length, books):
    source = str(tmp_path / ("books" if books else "heldout"))
    monkeypatch.setenv("LONG_PPL_BOOKS" if books else "LONG_PPL_DATA", source)

    class Tokenizer:
        def decode(self, ids):
            return bytes(ids).decode()

        def __call__(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return {"input_ids": text.encode()}

    def rows(path, name, tokenizer, longest, point):
        assert (path, longest, point) == (source, 1048576, length)
        for token in (65, 66):
            yield array("I", [token]) * (length - 4096) + array("I", [token + 2]) * 4096

    monkeypatch.setattr(ppl, "_rows", rows)
    monkeypatch.setattr(ppl, "_tokenizer", lambda _: ("test", Tokenizer()))
    if books:
        data = ppl.long_ppl_books(point=length, min_length=1048576)["test"]
    else:
        data = (ppl.long_ppl_1m if length == 1048576 else ppl.long_ppl_512k)()["test"]
    assert isinstance(data.data, datasets.table.MemoryMappedTable)
    assert len(data) == 2
    original = datasets.fingerprint.Hasher()
    for i, (context, tail) in enumerate([("A", "C"), ("B", "D")]):
        row = dict(context=context * (length - 4096), continuation=tail * 4096, length=length,
                   tail_tokens=4096, tail_bytes=4096)
        original.update(row)
        assert data[i] == row
    assert data._fingerprint == original.hexdigest()


def test_manual_json_and_prepared_arrow_agree(tmp_path, monkeypatch):
    monkeypatch.setenv("BABILONG_DIR", str(tmp_path))
    arrow, source = babi.plain_paths("1m", "qa1")
    source.parent.mkdir(parents=True)
    rows = [dict(input=("文\n] \\\" " * 210000) + str(i), question="Who?", target="Alice") for i in range(2)]
    rows[1] = dict(reversed(list(rows[1].items())))  # JSON keys need not be in the same order.
    source.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manual = babi.load_dataset(length="1m", qa_split="qa1")["qa1"]
    assert isinstance(manual.data, datasets.table.MemoryMappedTable)
    assert list(manual) == rows
    assert not arrow.exists() and hashlib.sha256(source.read_bytes()).hexdigest() == digest
    # A prepared file takes precedence, even if the manual JSON is unreadable.
    shutil.copyfile(manual.cache_files[0]["filename"], arrow)
    source.write_text("bad data")
    prepared = babi.load_plain("1m", "qa1")
    assert prepared.cache_files == [{"filename": str(arrow)}]
    assert list(prepared) == rows


@pytest.mark.parametrize("invalid", ["[]", "[{}", "[{},]", "[{} {}]", "[{}]extra", "[null]"])
def test_invalid_json_fails_without_skipping_rows(tmp_path, monkeypatch, invalid):
    monkeypatch.setenv("BABILONG_DIR", str(tmp_path))
    _, source = babi.plain_paths("512k", "qa3")
    source.parent.mkdir(parents=True)
    source.write_text(invalid)
    with pytest.raises(ValueError, match="BABILong 512k/qa3"):
        babi.load_plain("512k", "qa3")
