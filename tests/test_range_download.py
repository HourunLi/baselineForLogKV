"""Exercise spawned workers without internet access or model-sized fixtures."""
import hashlib
import os
from pathlib import Path

import pytest
import requests

from lla_bench import range_download as ranges

DATA = bytes(range(251)) * 31
SHA = hashlib.sha256(DATA).hexdigest()


def serve(url, start, verify_ssl, end):
    assert verify_ssl is False
    root = Path(url)
    (root / f"request-{start}-{end}").write_text(str(os.getpid()))
    response = requests.Response()
    response.status_code = 206
    response.headers["Content-Range"] = f"bytes {start}-{end}/{len(DATA)}"
    response._content = DATA[start:end + 1]
    response._content_consumed = True
    if (root / "ignore").exists():
        response.status_code = 200
    if (root / "misaligned").exists() and end:
        response.headers["Content-Range"] = "bytes 0-0/1"
    return response


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(ranges, "MIN_BYTES", 1)
    target = tmp_path / "model"
    folder = tmp_path / f".model.{SHA[:16]}.ranges"
    folder.mkdir()
    return target, folder


def test_spawn_resume_and_publish(checkpoint, monkeypatch):
    target, folder = checkpoint
    first = len(DATA) // ranges.PARTS
    (folder / "0").write_bytes(DATA[:first])
    (folder / "1").write_bytes(DATA[first:first + 7])
    args = (str(target.parent), target, len(DATA), SHA, 3, False, False, serve)
    with monkeypatch.context() as ctx:
        def fail_copy(src, dest, length):
            dest.write(src.read(1))
            raise OSError("write failed")
        ctx.setattr(ranges.shutil, "copyfileobj", fail_copy)
        with pytest.raises(OSError, match="write failed"):
            ranges.download_ranges(*args)
    assert not target.exists()
    assert not (target.parent / f"request-0-{first - 1}").exists()
    request = target.parent / f"request-{first + 7}-{2 * len(DATA) // ranges.PARTS - 1}"
    assert int(request.read_text()) != os.getpid()
    assert ranges.download_ranges(*args[:-1], None)  # Verified parts need no network.
    assert target.read_bytes() == DATA and not folder.exists()


@pytest.mark.parametrize("mode", ["ignore", "misaligned", "corrupt", "force"])
def test_protect_previous_file_and_clean_up(checkpoint, mode):
    target, folder = checkpoint
    cached = target.parent / "blob"
    cached.write_bytes(b"previous")
    os.link(cached, target)
    (target.parent / mode).touch()
    (folder / "0").write_bytes(b"x" * (len(DATA) // ranges.PARTS))
    result = ranges.download_ranges(str(target.parent), target, len(DATA), SHA, 2, False, mode == "force", serve)
    assert result == (mode == "force")
    assert target.read_bytes() == (DATA if result else b"previous")
    assert cached.read_bytes() == b"previous"
    if mode in ("ignore", "misaligned"):
        assert (folder / "0").read_bytes() == b"x" * (len(DATA) // ranges.PARTS)
    else:
        assert not folder.exists()
