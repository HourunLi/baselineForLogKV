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
    "https://us.aws.cdn.hf.co/file", "https://us.aws.cdn.hf.co/file?Signature=",
    "https://us.aws.cdn.hf.co/file?X-Amz-Signature=%20",
    "https://us.aws.cdn.hf.co.invalid/file?Signature=signed", "https://eu.aws.cdn.hf.co/file?Signature=signed",
    "http://us.aws.cdn.hf.co/file?Signature=signed", "https://user@us.aws.cdn.hf.co/file?Signature=signed",
    "https://us.aws.cdn.hf.co:8443/file?Signature=signed",
])
def test_block_redirect_before_request(release, tmp_path, location):
    _, urls, replies = release
    replies.append(reply(308, Location=location + ("&" if "?" in location else "?") + "secret=PRIVATE"))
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


def test_zero_based_range_follows_signed_redirect(release):
    _, urls, replies = release
    url = f"{nv.MIRROR}/{nv.REPO}/resolve/{nv.REVISION}/{nv.MODEL}"
    signed = "https://cdn-lfs-us-1.hf.co/file?Signature=PRIVATE"
    replies.extend([reply(302, Location=signed), reply(206, b"mega")])
    with nv._open(url, 0, True, end=3) as response:
        assert response.content == b"mega"
    assert urls == [(url, "bytes=0-3"), (signed, "bytes=0-3")]


@pytest.mark.parametrize("key", ["Signature", "X-Amz-Signature"])
def test_signed_aws_redirect_preserves_range(release, key):
    _, urls, replies = release
    url = f"{nv.MIRROR}/{nv.REPO}/resolve/{nv.REVISION}/{nv.MODEL}"
    signed = f"https://us.aws.cdn.hf.co:443/file?{key}=PRIVATE"
    replies.extend([reply(302, Location=signed), reply(206, b"tron")])
    log = []
    with nv._open(url, 4, True, end=7, log=log) as response:
        assert response.content == b"tron"
    assert urls == [(url, "bytes=4-7"), (signed, "bytes=4-7")]
    assert "PRIVATE" not in str(log)


def test_failed_single_stream_fallback_keeps_previous_ranges(release, tmp_path, monkeypatch):
    import range_download as ranges

    monkeypatch.setattr(ranges, "MIN_BYTES", 8)
    monkeypatch.setattr(ranges, "PARTS", 2)
    _, urls, replies = release
    (tmp_path / nv.SPM).write_bytes(b"spm")
    folder = ranges.range_folder(tmp_path / nv.MODEL, nv.FILES[nv.MODEL][1])
    folder.mkdir(parents=True)
    (folder / "0").write_bytes(b"mega")
    replies.extend([reply(200), reply(200, b"me"), reply(404)])
    with pytest.raises(RuntimeError, match="HTTP 404"):
        nv.prepare(tmp_path)
    assert (folder / "0").read_bytes() == b"mega"
    replies.extend([reply(200), reply(206, b"gatron", **{"Content-Range": "bytes 2-7/8"})])
    nv.prepare(tmp_path)
    assert [r for _, r in urls] == ["bytes=0-0", None, "bytes=2-", "bytes=0-0", "bytes=2-"]
    assert not folder.exists()
    nv.verify(tmp_path)


@pytest.mark.parametrize("old", [b"megatron", b"partial"])
def test_force_fresh_files_ignores_cache_and_previous_size(release, tmp_path, old):
    _, urls, replies = release
    (tmp_path / nv.SPM).write_bytes(b"spm")
    model = tmp_path / nv.MODEL
    model.parent.mkdir(parents=True)
    model.write_bytes(old)
    blob = tmp_path / "hub" / ("models--" + nv.REPO.replace("/", "--")) / "blobs" / nv.FILES[nv.MODEL][1]
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"megatron")
    replies.extend([reply(200, b"spm"), reply(200, b"megatron")])
    nv.prepare(tmp_path, workers=1, force=True)
    assert [r for _, r in urls] == [None, None]
    assert model.read_bytes() == blob.read_bytes() == b"megatron"
    nv.verify(tmp_path)


def test_force_keeps_old_model_if_replacement_fails_hash(release, tmp_path):
    _, _, replies = release
    replies.extend([reply(200, b"spm"), reply(200, b"megatron")])
    nv.prepare(tmp_path)
    replies.extend([reply(200, b"spm")] + [reply(200, b"badbytes") for _ in range(6)])
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        nv.prepare(tmp_path, force=True)
    nv.verify(tmp_path)
    assert list((tmp_path / nv.MODEL).parent.iterdir()) == [tmp_path / nv.MODEL]


@pytest.mark.parametrize("name", ["download.log", nv.MODEL, "release", "tokenizer.json", "nvidia.json"])
def test_reject_links_before_force(release, tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    other = tmp_path / "external"
    other.write_bytes(b"keep")
    path.symlink_to(other)
    with pytest.raises(ValueError, match="ordinary"):
        nv.prepare(tmp_path, force=True)
    assert path.is_symlink() and other.read_bytes() == b"keep"
    assert not release[1]


def test_force_parallel_archive_dispatched_and_checked(release, tmp_path, monkeypatch):
    import range_download

    calls = []

    def dispatch(url, target, size, digest, workers, verify_ssl, force, opener):
        if target.name == nv.SPM:
            return False
        assert url == f"{nv.MIRROR}/{nv.REPO}/resolve/{nv.REVISION}/{nv.MODEL}"
        assert target == tmp_path / nv.MODEL and (size, digest) == nv.FILES[nv.MODEL]
        assert workers == 8 and verify_ssl and force and opener is nv._open
        calls.append(target)
        target.write_bytes(b"badbytes")  # caller must recheck the copy
        return True

    monkeypatch.setattr(range_download, "download_ranges", dispatch)
    release[2].append(reply(200, b"spm"))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        nv.prepare(tmp_path, workers=8, force=True)
    assert calls == [tmp_path / nv.MODEL] and not (tmp_path / "nvidia.json").exists()


@pytest.mark.parametrize("workers", [0, 17])
def test_workers_range_checked_before_download(release, tmp_path, workers):
    with pytest.raises(ValueError, match="workers"):
        nv.prepare(tmp_path, workers=workers)
    assert not release[1] and not list(tmp_path.iterdir())


def test_force_detaches_single_stream_hard_links(release, tmp_path):
    _, _, replies = release
    blob = tmp_path / "shared"
    blob.write_bytes(b"keep")
    for name in nv.FILES:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.hardlink_to(blob)
    replies.extend([reply(200, b"spm"), reply(200, b"megatron")])
    nv.prepare(tmp_path, workers=1, force=True)
    nv.verify(tmp_path)
    assert blob.read_bytes() == b"keep" and blob.stat().st_nlink == 1
    (tmp_path / "download.log").unlink()
    (tmp_path / "download.log").hardlink_to(blob)
    with pytest.raises(ValueError, match="hard-linked"):
        nv.prepare(tmp_path, force=True)
    assert blob.read_bytes() == b"keep"


def test_hybrid_offline_verification(release, tmp_path, monkeypatch):
    import json

    release[2].extend([reply(200, b"spm"), reply(200, b"megatron")])
    nv.prepare(tmp_path)
    with pytest.raises(ValueError, match=nv.HYBRID_REPO):
        nv.verify(tmp_path, nv.HYBRID_REPO)
    manifest = tmp_path / "nvidia.json"
    meta = json.loads(manifest.read_text())
    meta.update(repo=nv.HYBRID_REPO, revision=nv.HYBRID_REVISION)
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=nv.REPO):
        nv.verify(tmp_path)
    with pytest.raises(ValueError, match="Unexpected release"):
        nv.verify(tmp_path, nv.HYBRID_REPO)
    monkeypatch.setattr(nv, "HYBRID_FILES", nv.FILES)
    assert nv.verify(tmp_path, nv.HYBRID_REPO) == meta
    (tmp_path / nv.MODEL).write_bytes(b"badbytes")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        nv.verify(tmp_path, nv.HYBRID_REPO)
