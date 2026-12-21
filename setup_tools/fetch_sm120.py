"""Pinned-size, resumable range downloads for the Windows release."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2

from .build_sm120 import digest

SIZES = json.loads(Path(__file__).with_name("sm120_sizes.json").read_bytes())
BLOCK = 8 * 1024**2


def fetch_file(url, path, expected):
    size = SIZES[path.name]
    if path.exists():
        if path.stat().st_size == size and digest(path) == expected:
            print("verified", path.name, flush=True)
            return
        raise ValueError(f"Unexpected local file: {path}. Move it aside before retrying.")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    state = path.with_name(path.name + ".ranges")
    if not part.exists() or part.stat().st_size != size:
        state.unlink(missing_ok=True)
        with part.open("wb") as out:
            out.truncate(size)
    done = set(map(int, state.read_text().split())) if state.exists() else set()
    offsets = range(0, size, BLOCK)
    lock = threading.Lock()
    print(path.name, len(done), "/", len(offsets), flush=True)

    def get(start):
        end = min(size, start + BLOCK) - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        for attempt in range(8):
            try:
                with client.stream("GET", url, headers=headers) as response:
                    response.raise_for_status()
                    if size > BLOCK and response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Remote does not support the requested byte range")
                    data = response.read()
                    if len(data) != end - start + 1:
                        raise ValueError("Unexpected download length")
                break
            except (httpx2.HTTPError, ValueError) as exc:
                if attempt == 7:
                    raise RuntimeError(f"{path.name}: range {start} failed ({type(exc).__name__})") from None
                time.sleep(attempt + 1)
        with part.open("r+b") as out:
            out.seek(start)
            out.write(data)
        with lock:
            with state.open("a", encoding="ascii") as log:
                log.write(f"{start}\n")
            done.add(start)
            if len(done) % 32 == 0:
                print(path.name, len(done), "/", len(offsets), flush=True)

    with httpx2.Client(timeout=90, follow_redirects=True) as client, ThreadPoolExecutor(8) as pool:
        jobs = [start for start in offsets if start not in done]
        # A failed source should not enqueue hours of further retries.
        for i in range(0, len(jobs), 32):
            list(pool.map(get, jobs[i:i + 32]))
    if digest(part) != expected:
        state.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch: {path.name}. Retry to replace the partial data.")
    part.replace(path)
    state.unlink(missing_ok=True)
    print("verified", path.name, flush=True)
