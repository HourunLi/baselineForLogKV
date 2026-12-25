"""Bounded multi-process downloads for one pinned checkpoint on an ordinary-file mount."""
import hashlib
import multiprocessing
import shutil
import time
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait


MIN_BYTES = 64 << 20
PARTS = 16  # Stable boundaries allow resuming with a different worker count.


class _NoRange(Exception):
    pass


def _receive(opener, url, verify_ssl, size, path, start, end):
    import requests

    for attempt in range(6):
        offset = start + (path.stat().st_size if path and path.exists() else 0)
        if offset == end + 1:
            return
        address = f"{url}?_retry={time.time_ns()}" if attempt else url
        delay = 2 ** attempt
        try:
            with opener(address, offset, verify_ssl, end) as response:
                status = response.status_code
                reason = f"HTTP {status}"
                if status == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise _NoRange("incorrect Content-Range")
                    if path is None:  # One-byte probe before starting any processes.
                        return
                    with path.open("ab" if offset > start else "wb") as dest:
                        for block in response.iter_content(1 << 20):
                            if offset + len(block) > end + 1:
                                raise _NoRange("oversized response")
                            dest.write(block)
                            offset += len(block)
                    if offset == end + 1:
                        return
                    reason = "short read"
                elif status in (200, 400, 416):
                    raise _NoRange(reason)
                elif status == 429:
                    after = response.headers.get("Retry-After", "")
                    delay = min(int(after), 300) if after.isdigit() else 60
                elif status not in (403, 408, 500, 502, 503, 504):
                    raise RuntimeError(f"Cannot download bytes {offset}-{end}: {reason}")
        except requests.exceptions.SSLError:
            raise RuntimeError("TLS verification failed. Check REQUESTS_CA_BUNDLE.") from None
        except requests.RequestException as exc:
            reason = type(exc).__name__  # Signed URLs must not appear in tracebacks.
        if attempt == 5:
            raise RuntimeError(f"Cannot download bytes {offset}-{end} after 6 attempts: {reason}")
        print(f"Range {start}-{end}: {reason}, retrying via mirror in {delay}s", flush=True)
        time.sleep(delay)


def range_folder(target, digest):
    return target.with_name(f".{target.name}.{digest[:16]}.ranges")


def clear_ranges(folder):
    if folder.is_symlink() or not folder.is_dir():
        return
    for i in range(PARTS):
        (folder / str(i)).unlink(missing_ok=True)
    if not any(folder.iterdir()):
        folder.rmdir()


def download_ranges(url, target, size, digest, workers, verify_ssl, force, opener):
    """Return False to use the caller's verified single-stream downloader."""
    if workers == 1 or size < MIN_BYTES:
        return False
    folder = range_folder(target, digest)
    if folder.is_symlink() or target.is_symlink():
        raise ValueError(f"Expected ordinary files for {target}")
    folder.mkdir(mode=0o700, exist_ok=True)
    parts, pending = [], []
    resumed = 0
    for i in range(PARTS):
        path = folder / str(i)
        start, stop = size * i // PARTS, size * (i + 1) // PARTS
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected an ordinary file: {path}")
        length = path.stat().st_size if path.exists() else 0
        if path.exists() and (force or length > stop - start or path.stat().st_nlink > 1):
            path.unlink()
            length = 0
        resumed += length
        if length < stop - start:
            pending.append((path, start, stop - 1))
        parts.append(path)

    started = time.monotonic()
    try:
        if resumed:
            print(f"{target.name}: resuming {resumed}/{size} bytes from ranges", flush=True)
        if pending:
            _receive(opener, url, verify_ssl, size, None, 0, 0)
            count = min(workers, len(pending))
            print(f"{target.name}: {count} processes, {len(pending)}/{PARTS} ranges pending", flush=True)
            with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = [pool.submit(_receive, opener, url, verify_ssl, size, *part) for part in pending]
                try:
                    while jobs:
                        done, jobs = wait(jobs, timeout=10, return_when=FIRST_EXCEPTION)
                        for job in done:
                            job.result()
                        received = sum(p.stat().st_size for p in parts if p.exists())
                        speed = (received - resumed) / max(time.monotonic() - started, 0.001)
                        print(f"{target.name}: {PARTS-len(jobs)}/{PARTS} ranges complete, "
                              f"{100*received/size:.1f}%, {speed / 2**20:.2f} MiB/s", flush=True)
                finally:
                    for job in jobs:
                        job.cancel()
    except _NoRange as exc:
        # Keep partial ranges until the single-stream fallback verifies successfully.
        if not any(folder.iterdir()):
            folder.rmdir()
        print(f"{target.name}: {exc}, falling back to a single stream", flush=True)
        return False

    # Check the ordered bytes before replacing even a single byte of an older checkpoint.
    sha = hashlib.sha256()
    for path in parts:
        with path.open("rb") as src:
            for block in iter(lambda: src.read(4 << 20), b""):
                sha.update(block)
    valid = sha.hexdigest() == digest
    if valid:
        print(f"{target.name}: SHA-256 verified, writing {size} bytes", flush=True)
        # Unlink only after verification so a hard-linked Hub blob is never truncated.
        if target.exists():
            target.unlink()
        dest = target.open("xb")
        try:
            with dest:
                for path in parts:
                    with path.open("rb") as src:
                        shutil.copyfileobj(src, dest, length=4 << 20)
        except (OSError, KeyboardInterrupt):
            target.unlink(missing_ok=True)
            raise
    else:
        print(f"{target.name}: range SHA-256 mismatch, retrying as a single stream", flush=True)
    clear_ranges(folder)
    return valid
