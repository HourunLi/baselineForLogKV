"""Download the published native HAttention checkpoint as verified ordinary files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import monotonic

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

    def __init__(self, name, size):
        self.name = name
        self.size = size
        self.received = 0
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
        previous, started = 0, self.started
        while not self.stop.wait(5):
            previous = self.report(previous, started)
            started = monotonic()

    def __enter__(self):
        self.started = monotonic()
        self.report(0, self.started)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        self.report(0, self.started)


def download(folder, verify_ssl):
    # This helper enables network access for data preparation. Never import it during evaluation.
    from .unused.fetch_long_eval_data import patch_requests
    import requests

    patch_requests(verify_ssl)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    folder.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        path = folder / name
        if path.is_symlink() or path.exists():
            if not _matches(path, size, digest):
                raise ValueError(f"unexpected existing file, use a clean checkpoint directory: {path}")
            continue
        url = f"{endpoint}/{REPO}/resolve/{REVISION}/mamba-2/{name}"
        with TransferProgress(name, size) as progress, requests.get(url, stream=True, timeout=(60, 300)) as response:
            response.raise_for_status()
            dest = NamedTemporaryFile(dir=folder, delete=False)
            temp = Path(dest.name)
            try:
                with dest:
                    for block in response.iter_content(256 << 10):
                        dest.write(block)
                        progress.received += len(block)
                if not _matches(temp, size, digest):
                    raise IOError(f"incomplete or corrupt download: {path}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        print(f"verified {path} ({size} bytes)", flush=True)

    (folder / "hattention_source.json").write_text(json.dumps(published_source(folder), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify-ssl", action="store_true")
    args = p.parse_args()
    download(args.folder, args.verify_ssl)
