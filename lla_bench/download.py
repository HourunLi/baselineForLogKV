"""Download the published native HAttention checkpoint as verified ordinary files."""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep, time_ns
from urllib.parse import parse_qs, urljoin, urlsplit

MIRROR = "https://hf-mirror.com"
REPO = "hanguo/log-linear-attention"
REVISION = "29374fef386e0b8dcce9bfbd14cbcee8334954a1"
# Pinned mamba-2 files, independent of the download mirror and copied file mtimes.
FILES = {
    "config.json": (972, "2f8efa96dede9223eddcaacd3529b2784bcea1730f8e5bdcd15d4a7c79086c48"),
    "generation_config.json": (132, "8e70fb898d6262c85f9c3d6116658cce9f4e83ed241bcfafa44824ca480b4b2b"),
    "special_tokens_map.json": (414, "6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0"),
    "tokenizer.json": (3505751, "1d5b9634c23bdd4540f633d327120e1fa4b57a2a723a56d7a92debfc4d15c061"),
    "tokenizer_config.json": (1025, "bc2780865d5242dcc7b117c30ddd86c98768cef4e596179b5de26e45ee1ea379"),
    "LICENSE": (1084, "5460751695e4edd39d460a00ee2391389e928a7aad1538c3604257dae0ae2277"),
    "model.safetensors": (3301893488, "b53e4e85b6cfe2d55824940625e2e30fb259339c4b1c786bf0c38a9661d1ac4c"),
}


def _matches(path, size, expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def _cached(name, size, digest):
    home = os.getenv("HF_HOME") or Path(os.getenv("XDG_CACHE_HOME") or "~/.cache") / "huggingface"
    hub = os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or Path(home) / "hub"
    repo = (Path(hub).expanduser() / f"models--{REPO.replace('/', '--')}").resolve()
    snapshot = repo / "snapshots" / REVISION / "mamba-2" / name
    for candidate in (snapshot, repo / "blobs" / digest):
        # Snapshot entries may point to immutable blobs inside this repository cache.
        source = candidate.resolve()
        if source.is_relative_to(repo) and _matches(source, size, digest):
            return source


def published_source(folder, *, verified=None):
    """Hash once per node. Workers check files still match the just-verified local snapshot."""
    for extra in ("model.safetensors.index.json", "added_tokens.json", "tokenizer.model"):
        if (folder / extra).exists():
            raise ValueError(f"unexpected asset in native 825M directory: {folder / extra}")
    files = {}
    for name, (size, digest) in FILES.items():
        path = folder / name
        if verified is None and not _matches(path, size, digest):
            raise ValueError(f"missing or invalid {REPO}@{REVISION}/mamba-2 file: {path}")
        stat = path.stat()
        files[name] = {"size": size, "mtime_ns": stat.st_mtime_ns, "digest": digest}
        if stat.st_size != size or path.is_symlink():
            raise ValueError(f"checkpoint changed: {path}")
    source = {"repository": REPO, "revision": REVISION, "subfolder": "mamba-2", "files": files}
    if verified is not None and source != verified:
        raise ValueError("native 825M checkpoint changed after launch verification")
    return source


class TransferProgress:
    """Print newline-delimited updates, including when a network read stalls."""

    def __init__(self, name, size, offset):
        self.name = name
        self.size = size
        self.offset = self.received = offset
        self.stop = Event()
        self.thread = Thread(target=self.monitor, daemon=True)

    def report(self, previous, started):
        count = self.received
        speed = (count - previous) / max(monotonic() - started, 1e-9)
        remaining = max(self.size - count, 0)
        eta = "0s" if not remaining else (f"{remaining / speed:.0f}s" if speed else "estimating")
        print(f"{self.name}  {100 * count / max(self.size, 1):.1f}%  "
              f"{count / 2**20:.2f}/{self.size / 2**20:.2f} MiB  "
              f"{speed / 2**20:.2f} MiB/s  ETA {eta}", flush=True)
        return count

    def monitor(self):
        previous, started = self.offset, self.started
        while not self.stop.wait(5):
            previous = self.report(previous, started)
            started = monotonic()

    def __enter__(self):
        self.started = monotonic()
        self.report(self.offset, self.started)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        self.report(self.offset, self.started)


def _open(url, offset, verify_ssl, end=None):
    import requests

    headers = {"Accept-Encoding": "identity", "Cache-Control": "no-cache", "Pragma": "no-cache"}
    if offset or end is not None:
        headers["Range"] = f"bytes={offset}-{'' if end is None else end}"
    for _ in range(6):
        # Public files only. Suppress implicit .netrc auth and check each hop before sending.
        response = requests.get(url, stream=True, timeout=(60, 300), headers=headers,
                                allow_redirects=False, verify=verify_ssl, auth=lambda request: request)
        if not response.is_redirect:
            return response
        with response:
            url = urljoin(url, response.headers["Location"])
            target = urlsplit(url)
            host = target.hostname or ""
            cdn = host in {"cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co"} or re.fullmatch(
                r"cdn-lfs(?:-[a-z0-9-]+)?\.(?:hf|huggingface)\.co", host)
            query = parse_qs(target.query)
            signed = any(value.strip() for key in ("Signature", "X-Amz-Signature") for value in query.get(key, ()))
            allowed = host == "hf-mirror.com" or (cdn and signed)
            if not allowed or target.scheme != "https" or target.netloc.lower() not in {host, f"{host}:443"}:
                raise RuntimeError(f"{MIRROR} returned HTTP {response.status_code} redirect to {host}, redirect blocked. "
                                   "Only the mirror and signed Hugging Face CDN links are allowed. "
                                   "Use a node where the mirror serves the files, then copy the verified directory.")
            if host != "hf-mirror.com":
                print(f"Following HTTP {response.status_code} redirect to {host}", flush=True)
    raise RuntimeError(f"Too many redirects from {MIRROR}")


def _fetch(url, part, name, size, digest, verify_ssl, retries=5):
    import requests

    if _matches(part, size, digest):
        return
    for attempt in range(retries + 1):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            part.unlink()
            offset = 0
        # Refresh expired redirects from the original, pinned mirror URL.
        address = f"{url}?_retry={time_ns()}" if attempt else url
        wait = min(2 ** attempt, 60)
        try:
            with _open(address, offset, verify_ssl) as response:
                status = response.status_code
                if status in (200, 206):
                    if status == 200:
                        offset = 0  # Server ignored Range. Never append the full file.
                    elif response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                        raise RuntimeError(f"{name}: invalid Content-Range from {MIRROR}")
                    with TransferProgress(name, size, offset) as progress, part.open("ab" if offset else "wb") as dest:
                        for block in response.iter_content(256 << 10):
                            if progress.received + len(block) > size:
                                break
                            dest.write(block)
                            progress.received += len(block)
                    if _matches(part, size, digest):
                        return
                    failure = "incomplete download or SHA-256 mismatch"
                else:
                    failure = f"HTTP {status} from {urlsplit(response.url).hostname}"
                    if status == 429:
                        after = response.headers.get("Retry-After", "")
                        wait = min(int(after), 300) if after.isdigit() else 60
                    elif status == 416 and offset:
                        part.unlink()
                    elif status not in (403, 408, 500, 502, 503, 504):
                        raise RuntimeError(f"{name}: {failure}")
        except requests.exceptions.SSLError:
            raise RuntimeError(f"{name}: TLS verification failed. Check REQUESTS_CA_BUNDLE.") from None
        except requests.RequestException as exc:
            failure = type(exc).__name__  # Signed URLs can appear in exception messages.
        if attempt == retries:
            raise RuntimeError(f"{name}: {failure} after {attempt + 1} attempts via {MIRROR}")
        print(f"{name}: {failure}, retry {attempt + 1}/{retries} via {MIRROR} in {wait}s", flush=True)
        sleep(wait)


def download(folder, verify_ssl=True, *, workers=4, force=False):
    from .range_download import clear_ranges, download_ranges, range_folder

    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    manifest = folder / "hattention_source.json"
    if folder.is_symlink() or manifest.is_symlink():
        raise ValueError(f"expected ordinary checkpoint directory and manifest: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    if not verify_ssl:
        print("WARNING: TLS certificate verification is disabled. Use --verify-ssl and a trusted "
              "REQUESTS_CA_BUNDLE for a private CA. Pinned SHA-256 checks remain mandatory.", flush=True)
    for name, (size, digest) in FILES.items():
        path = folder / name
        part = folder / f"{name}.part"
        for candidate in (path, part):
            if candidate.is_symlink() or (candidate.exists() and not candidate.is_file()):
                raise ValueError(f"expected an ordinary file: {candidate}")
        if not force and path.exists():
            if not _matches(path, size, digest):
                raise ValueError(f"unexpected existing file, use --force to replace it: {path}")
            print(f"verified existing {path} ({size} bytes)", flush=True)
            continue
        ranges = range_folder(path, digest)
        source = None if force else _cached(name, size, digest)
        if source is None:
            print(f"Fetching {name} from {MIRROR}", flush=True)
            url = f"{MIRROR}/{REPO}/resolve/{REVISION}/mamba-2/{name}"
            if force:
                part.unlink(missing_ok=True)
            use_ranges = not part.exists() or (ranges.exists() and part.stat().st_size < size)
            if use_ranges and download_ranges(url, path, size, digest, workers, verify_ssl, force, _open):
                part.unlink(missing_ok=True)
                continue
            _fetch(url, part, name, size, digest, verify_ssl)
            source = part
        else:
            print(f"Reusing verified cached {name}", flush=True)
        # On bucket mounts, replace an old file only after verifying the new bytes.
        if force:
            path.unlink(missing_ok=True)
        dest = path.open("xb")
        try:
            with dest, source.open("rb") as src:
                shutil.copyfileobj(src, dest, length=4 << 20)
        except (OSError, KeyboardInterrupt):
            path.unlink(missing_ok=True)
            raise
        if source == part:
            part.unlink()
        clear_ranges(ranges)
        print(f"verified {path} ({size} bytes)", flush=True)

    manifest.write_text(json.dumps(published_source(folder), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify-ssl", action=argparse.BooleanOptionalAction, default=True,
                   help="verify TLS certificates (default). Disabling verification is insecure")
    p.add_argument("--workers", type=int, choices=range(1, 17), default=4, metavar="N",
                   help="parallel processes for large files (1-16, default 4). Use 1 for a single stream")
    p.add_argument("--force", action="store_true",
                   help="download all seven files afresh, ignoring local caches and partial downloads")
    args = p.parse_args()
    download(args.folder, args.verify_ssl, workers=args.workers, force=args.force)
