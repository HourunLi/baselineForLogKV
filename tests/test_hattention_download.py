"""Exercise the actual requests redirect and streaming paths without network or real weights."""
import hashlib
import json
from unittest.mock import Mock

import pytest
import requests

from lla_bench import download


NAME = "model.safetensors"
DATA = b"abcdef"
URL = f"https://hf-mirror.com/{download.REPO}/resolve/{download.REVISION}/mamba-2/{NAME}"


def reply(status, data=b"", **headers):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers)
    response._content, response._content_consumed = data, True
    return response


@pytest.fixture
def mirror(monkeypatch, tmp_path):
    monkeypatch.setattr(download, "FILES", {NAME: (len(DATA), hashlib.sha256(DATA).hexdigest())})
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/trusted.pem")
    monkeypatch.setattr(download, "sleep", Mock())
    replies, sent = [], []

    def send(self, request, **kwargs):
        sent.append(request)
        assert kwargs["verify"] == "/trusted.pem" and kwargs["stream"]
        assert "Authorization" not in request.headers
        response = replies.pop(0)
        if isinstance(response, Exception):
            raise response
        response.url = request.url
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return replies, sent


@pytest.mark.parametrize("cdn", ["cas-bridge.xethub.hf.co/file?X-Amz-Signature", "cdn-lfs-us-1.hf.co/file?Signature"])
def test_retry_from_mirror_and_verify_offline(tmp_path, mirror, capsys, cdn):
    replies, sent = mirror
    replies.extend([reply(302, Location="/resolve/file"),
                    reply(302, Location=f"https://{cdn}=secret"),
                    reply(403), reply(429, **{"Retry-After": "7"}), requests.Timeout("secret"),
                    reply(200, b"broken"), reply(200, DATA)])
    download.download(tmp_path, True)
    assert sent[0].url == URL
    assert all(request.url.startswith(URL + "?_retry=") for request in sent[3:])
    assert [call.args[0] for call in download.sleep.call_args_list] == [1, 7, 4, 8]
    assert "secret" not in capsys.readouterr().out
    assert (tmp_path / NAME).read_bytes() == DATA and not (tmp_path / f"{NAME}.part").exists()
    assert json.loads((tmp_path / "hattention_source.json").read_text()) == download.published_source(tmp_path)
    download.download(tmp_path, True)  # no responses left


@pytest.mark.parametrize("redirect", [
    "https://huggingface.co/file?Signature=secret", "https://evil.example/file?Signature=secret",
    "http://hf-mirror.com/file", "https://user@hf-mirror.com/file", "https://cdn-lfs.hf.co/file",
    "https://cas-bridge.xethub.hf.co:8080/file?Signature=secret",
])
def test_reject_redirect_before_request(tmp_path, mirror, redirect):
    replies, sent = mirror
    replies.append(reply(308, Location=redirect))
    with pytest.raises(RuntimeError, match="redirect blocked") as error:
        download.download(tmp_path, True)
    assert len(sent) == 1 and "secret" not in str(error.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("status", [200, 206])
def test_resume_or_server_ignores_range(tmp_path, mirror, status):
    replies, sent = mirror
    replies.extend([reply(200, DATA[:2]), reply(302, Location="/cache/file"),
                    reply(206, DATA[2:], **{"Content-Range": "bytes 2-5/6"}) if status == 206 else reply(200, DATA)])
    download.download(tmp_path, True)
    assert sent[1].headers["Range"] == sent[2].headers["Range"] == "bytes=2-"
    assert (tmp_path / NAME).read_bytes() == DATA


def test_invalid_range_or_ssl_error_keeps_existing_partial(tmp_path, mirror):
    replies, sent = mirror
    part = tmp_path / f"{NAME}.part"
    part.write_bytes(DATA[:2])
    replies.extend([reply(206, DATA[1:], **{"Content-Range": "bytes 1-5/6"}), requests.exceptions.SSLError()])
    for message in ("Content-Range", "REQUESTS_CA_BUNDLE"):
        with pytest.raises(RuntimeError, match=message):
            download.download(tmp_path, True)
    assert len(sent) == 2 and part.read_bytes() == DATA[:2] and not (tmp_path / NAME).exists()


def test_reject_symlink_or_unverified_existing_file(tmp_path, mirror):
    part = tmp_path / f"{NAME}.part"
    part.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="ordinary file"):
        download.download(tmp_path, True)
    part.unlink()
    (tmp_path / NAME).write_bytes(b"broken")
    with pytest.raises(ValueError, match="unexpected existing"):
        download.download(tmp_path, True)
    assert (tmp_path / NAME).read_bytes() == b"broken"


@pytest.mark.parametrize("source", ["snapshot", "blob", "part"])
def test_reuse_verified_bytes_without_network(tmp_path, mirror, source):
    hub = tmp_path / "hub" / "models--hanguo--log-linear-attention"
    blob = hub / "blobs" / hashlib.sha256(DATA).hexdigest()
    if source == "part":
        (tmp_path / f"{NAME}.part").write_bytes(DATA)
    else:
        if source == "snapshot":
            snapshot = hub / "snapshots" / download.REVISION / "mamba-2" / NAME
            snapshot.parent.mkdir(parents=True)
            blob = blob.with_name("git-blob")
            snapshot.symlink_to(blob)
        blob.parent.mkdir(parents=True)
        blob.write_bytes(DATA)
    download.download(tmp_path)
    assert (tmp_path / NAME).read_bytes() == DATA and not (tmp_path / NAME).is_symlink()
    assert not mirror[1]
    if source != "part":
        assert blob.read_bytes() == DATA and not blob.samefile(tmp_path / NAME)


def test_copy_failure_keeps_part_and_retries_without_network(tmp_path, mirror, monkeypatch):
    def interrupted(src, dest, length):
        dest.write(src.read(2))
        raise OSError("write failed")

    mirror[0].append(reply(200, DATA))
    with monkeypatch.context() as patch:
        patch.setattr(download.shutil, "copyfileobj", interrupted)
        with pytest.raises(OSError, match="write failed"):
            download.download(tmp_path)
    assert not (tmp_path / NAME).exists() and (tmp_path / f"{NAME}.part").read_bytes() == DATA
    download.download(tmp_path)
    assert (tmp_path / NAME).read_bytes() == DATA and len(mirror[1]) == 1


def test_explicit_insecure_mode_warns_and_still_checks_hash(tmp_path, monkeypatch, mirror, capsys):
    def untrusted(self, request, **kwargs):
        assert kwargs["verify"] is False
        return reply(200, b"broken")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", untrusted)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        download.download(tmp_path, verify_ssl=False)
    assert "TLS certificate verification is disabled" in capsys.readouterr().out
    assert not (tmp_path / NAME).exists() and not (tmp_path / "hattention_source.json").exists()
