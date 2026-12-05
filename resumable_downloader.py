#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""resumable-downloader: a lightweight multi-threaded resumable file downloader.

Features:
  - Multi-threaded range requests (configurable, default 12)
  - Resume from partially downloaded segments after interruption
  - Live progress with speed and ETA
  - Optional SHA256 integrity check
  - Only depends on `requests`

Usage:
  python resumable_downloader.py URL -o OUTPUT [--threads 12] [--sha256 HASH]

Example:
  python resumable_downloader.py https://example.com/bigfile.zip -o bigfile.zip --threads 16
"""

import argparse
import hashlib
import os
import sys
import threading
import time

try:
    import requests
except ImportError:
    sys.exit("This tool requires `requests`: pip install requests")


def get_total_size(url: str, retries: int = 5) -> int:
    for attempt in range(retries):
        try:
            r = requests.head(url, timeout=20, allow_redirects=True)
            if "Content-Length" in r.headers:
                return int(r.headers["Content-Length"])
            # Some hosts (e.g. raw.githubusercontent.com) omit HEAD headers:
            # fall back to a ranged GET and read Content-Range.
            r = requests.get(url, headers={"Range": "bytes=0-0"}, stream=True,
                             timeout=20, allow_redirects=True)
            cr = r.headers.get("Content-Range", "")
            if "/" in cr:
                return int(cr.rsplit("/", 1)[1])
            if "Content-Length" in r.headers:
                return int(r.headers["Content-Length"])
            r.close()
        except requests.RequestException:
            pass
        time.sleep(2 + attempt)
    raise RuntimeError("Cannot determine file size (HEAD and ranged GET both failed)")


def download_range(url, idx, start, end, part_path, retries=8):
    want = end - start + 1
    have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    for attempt in range(retries):
        if have >= want:
            return
        pos = start + have
        try:
            with requests.get(
                url, headers={"Range": f"bytes={pos}-{end}"}, stream=True, timeout=60
            ) as r:
                if r.status_code == 200 and pos != 0:
                    # Server ignored the Range header and returned the whole
                    # body; restart this segment from scratch.
                    have = 0
                    pos = start
                if r.status_code not in (200, 206):
                    time.sleep(2 + attempt * 2)
                    continue
                mode = "ab" if pos != start else "wb"
                with open(part_path, mode) as f:
                    for chunk in r.iter_content(256 * 1024):
                        if chunk:
                            f.write(chunk)
                            have = os.path.getsize(part_path)
                if have > want:
                    # Over-fetched (server sent more than requested); truncate.
                    with open(part_path, "r+b") as f:
                        f.truncate(want)
                    have = want
            if have >= want:
                return
        except requests.RequestException:
            time.sleep(2 + attempt * 2)
    raise RuntimeError(f"segment {idx} failed: {have}/{want} bytes")


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url", help="direct download URL")
    ap.add_argument("-o", "--output", required=True, help="output file path")
    ap.add_argument("--threads", type=int, default=12, help="number of parallel threads")
    ap.add_argument("--chunk-mb", type=int, default=8, help="segment size in MiB")
    ap.add_argument("--sha256", default="", help="expected SHA256 checksum (optional)")
    args = ap.parse_args()

    total = get_total_size(args.url)
    chunk = args.chunk_mb * 1024 * 1024
    parts_dir = args.output + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    ranges = [
        (i, i * chunk, min((i + 1) * chunk, total) - 1)
        for i in range((total + chunk - 1) // chunk)
    ]

    todo = []
    for idx, start, end in ranges:
        p = os.path.join(parts_dir, f"{idx:05d}.part")
        if not os.path.exists(p) or os.path.getsize(p) < end - start + 1:
            todo.append((idx, start, end))
    print(f"Size: {total / 1048576:.1f} MiB | {len(ranges)} segments | "
          f"resuming with {len(todo)} remaining", flush=True)

    lock = threading.Lock()
    initial_done = len(ranges) - len(todo)
    state = {"done": initial_done, "t0": time.time(), "last": initial_done}

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                idx, start, end = todo.pop(0)
            download_range(args.url, idx, start, end,
                           os.path.join(parts_dir, f"{idx:05d}.part"))
            with lock:
                state["done"] += 1
                d = state["done"]
                if d - state["last"] >= 5 or d == len(ranges):
                    elapsed = max(time.time() - state["t0"], 1)
                    spd = (d - initial_done) * chunk / elapsed / 1024
                    eta = (len(ranges) - d) * chunk / max(spd * 1024, 1) / 60
                    print(f"Progress: {d}/{len(ranges)} ({d * 100 // len(ranges)}%) "
                          f"~{spd:.0f} KB/s, ETA {eta:.0f} min", flush=True)
                    state["last"] = d

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print("Merging segments...", flush=True)
    with open(args.output, "wb") as out:
        for idx, _, _ in ranges:
            with open(os.path.join(parts_dir, f"{idx:05d}.part"), "rb") as pf:
                while True:
                    buf = pf.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)

    if os.path.getsize(args.output) != total:
        sys.exit("ERROR: merged size mismatch; parts kept for resume")

    if args.sha256:
        actual = sha256_of(args.output)
        if actual.lower() != args.sha256.lower():
            sys.exit(f"ERROR: SHA256 mismatch: {actual}")
        print(f"SHA256 OK: {actual}")

    import shutil
    shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"Done: {args.output} ({total / 1048576:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
