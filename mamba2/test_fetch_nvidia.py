"""Small, offline release fixtures. Never request a real checkpoint."""
import hashlib

import pytest
import requests

import fetch_nvidia as nv


@pytest.fixture
def release(tmp_path, monkeypatch):
    files = {nv.SPM: b"spm", nv.MODEL: b"megatron"}
    monkeypatch.setattr(nv, "FILES", {name: (len(data), hashlib.sha256(data).hexdigest())
                                      for name, data in files.items()})
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    monkeypatch.delenv("NVIDIA_VERIFIED_FILES", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)

    def convert(folder):
        assert (folder / nv.SPM).read_bytes() == files[nv.SPM]
        for name in nv.TOKENIZER_FILES:
            (folder / name).write_text("{}")

    monkeypatch.setattr(nv, "prepare_tokenizer", convert)
    waits, urls, responses = [], [], []
    monkeypatch.setattr(nv.time, "sleep", waits.append)

    def send(session, request, **kwargs):
        assert kwargs["verify"] is True and kwargs["allow_redirects"] is False
        assert "Authorization" not in request.headers
        assert request.headers["Accept-Encoding"] == "identity"
        urls.append((request.url, request.headers.get("Range")))
        response = responses.pop(0)
        response.url = request.url
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return waits, urls, responses


def reply(status, data=b"", **headers):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers)
    response._content = data
    response._content_consumed = True
    return response


def test_expired_redirect_rate_limit_and_interrupted_archive(release, tmp_path, capsys):
    waits, urls, replies = release
    mirror = f"https://hf-mirror.com/{nv.REPO}/resolve/{nv.REVISION}/"
    redirect = "https://cas-bridge.xethub.hf.co/download?Signature=PRIVATE"

    def interrupted(chunk_size):
        yield b"mega"
        raise requests.ConnectionError(redirect)

    partial = reply(200)
    partial.iter_content = interrupted
    replies.extend([reply(308, Location=redirect), reply(403), reply(429, **{"Retry-After": "7"}),
                    reply(200, b"spm"), partial, reply(206, b"tron", **{"Content-Range": "bytes 4-7/8"})])
    nv.prepare(tmp_path)
    assert nv.verify(tmp_path)["revision"] == nv.REVISION
    assert waits == [1, 7, 1]
    assert urls[0] == (mirror + nv.SPM, None) and urls[1] == (redirect, None)
    assert all(url.startswith(mirror + nv.SPM + "?") for url, _ in urls[2:4])
    assert urls[-1][0].startswith(mirror + nv.MODEL + "?") and urls[-1][1] == "bytes=4-"
    assert "PRIVATE" not in (tmp_path / "download.log").read_text() + capsys.readouterr().out
    nv.prepare(tmp_path)  # Both files already verified. No HTTP requests left.


@pytest.mark.parametrize("location", [
    "https://huggingface.co/file", "https://hf-mirror.com.invalid/file", "http://hf-mirror.com/file",
    "https://user@hf-mirror.com/file", "https://hf-mirror.com:8080/file",
    "https://cdn-lfs.hf.co.invalid/file?Signature=signed", "https://cdn-lfs.hf.co/file",
])
def test_block_redirect_before_request(release, tmp_path, location):
    _, urls, replies = release
    replies.append(reply(308, Location=location + "?secret=PRIVATE"))
    with pytest.raises(RuntimeError, match="Blocked HTTP 308 redirect") as exc:
        nv.prepare(tmp_path)
    assert len(urls) == 1 and "PRIVATE" not in str(exc.value)
    assert not (tmp_path / nv.SPM).exists() and not (tmp_path / "nvidia.json").exists()


def test_resume_previous_run_or_restart_without_appending_bad_range(release, tmp_path):
    _, urls, replies = release
    blob = tmp_path / "hub" / ("models--" + nv.REPO.replace("/", "--")) / "blobs" / nv.FILES[nv.SPM][1]
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"spm")
    model = tmp_path / nv.MODEL
    model.parent.mkdir(parents=True)
    model.write_bytes(b"mega")
    replies.extend([reply(206, b"junk", **{"Content-Range": "bytes 0-3/8"}), reply(200, b"badbytes"),
                    reply(200, b"megatron")])
    nv.prepare(tmp_path)
    assert [r for _, r in urls] == ["bytes=4-", None, None]
    assert model.read_bytes() == b"megatron" and not (tmp_path / nv.SPM).is_symlink()
    nv.verify(tmp_path)


def test_corrupt_or_denied_files_never_publish_manifest(release, tmp_path):
    _, urls, replies = release
    replies.extend([reply(200, b"bad") for _ in range(6)])
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        nv.prepare(tmp_path)
    assert len(urls) == 6 and not (tmp_path / "nvidia.json").exists()
    replies.append(reply(404, b"error page"))
    with pytest.raises(RuntimeError, match="HTTP 404"):
        nv.prepare(tmp_path)
    assert (tmp_path / nv.SPM).read_bytes() == b"bad"


@pytest.mark.parametrize("status", [200, 416])
def test_server_does_not_resume(release, tmp_path, status):
    _, urls, replies = release
    (tmp_path / nv.SPM).write_bytes(b"s")
    if status == 416:
        replies.append(reply(416))
    replies.extend([reply(200, b"spm"), reply(200, b"megatron")])
    nv.prepare(tmp_path)
    assert [r for _, r in urls] == ["bytes=1-"] + [None] * (2 if status == 416 else 1)
    nv.verify(tmp_path)


def test_never_retry_tls_error_without_verification(release, tmp_path, monkeypatch):
    calls = []

    def bad_certificate(*args, **kwargs):
        calls.append(kwargs["verify"])
        raise requests.exceptions.SSLError("PRIVATE")

    monkeypatch.setattr(requests, "get", bad_certificate)
    with pytest.raises(RuntimeError, match="REQUESTS_CA_BUNDLE"):
        nv.prepare(tmp_path)
    assert calls == [True] and "PRIVATE" not in (tmp_path / "download.log").read_text()
