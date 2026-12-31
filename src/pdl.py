#!/usr/bin/env python3
"""Parallel HTTP range downloader (stdlib only), resumable across restarts.

Usage:
    python pdl.py URL OUT [--conns N] [--retries N] [--sha256 HEX]

Splits the file into chunks, fetches them with concurrent Range requests,
keeps a `.part` file plus a `.done` chunk list so a killed download resumes,
then assembles and optionally verifies SHA-256.
Falls back to a single streaming request when the server ignores Range.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) pdl/1.1"
CHUNK_MIN = 4 * 1024 * 1024   # 4 MiB
CHUNK_MAX = 16 * 1024 * 1024  # 16 MiB


def _req(url, method="GET", headers=None, timeout=30):
    h = {"User-Agent": UA}
    if headers:
        h.update(headers)
    return urllib.request.Request(url, method=method, headers=h)


def probe(url):
    """Return (total_size, supports_range)."""
    try:
        with urllib.request.urlopen(_req(url, method="HEAD"), timeout=20) as r:
            size = int(r.headers.get("Content-Length") or 0)
            accept = (r.headers.get("Accept-Ranges") or "").lower()
            return size, ("bytes" in accept and size > 0)
    except Exception:
        try:
            with urllib.request.urlopen(_req(url, headers={"Range": "bytes=0-0"}), timeout=20) as r:
                cr = r.headers.get("Content-Range") or ""
                total = int(cr.split("/")[-1]) if "/" in cr else 0
                return total, r.status == 206 and total > 0
        except Exception:
            return 0, False


def fetch_chunk(url, start, end, attempts=8, proxy=None):
    last = None
    for i in range(attempts + (4 if proxy else 0)):
        use_proxy = bool(proxy) and i >= attempts
        try:
            req = _req(url, headers={"Range": f"bytes={start}-{end}"})
            if use_proxy:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
                resp = opener.open(req, timeout=90)
            else:
                resp = urllib.request.urlopen(req, timeout=90)
            with resp as r:
                chunks = []
                while True:
                    buf = r.read(1024 * 1024)
                    if not buf:
                        break
                    chunks.append(buf)
                data = b"".join(chunks)
            want = end - start + 1
            if len(data) == want:
                return data
            last = RuntimeError(f"short read {len(data)}/{want}")
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(min(1.5 * (i + 1), 8))
    raise RuntimeError(f"chunk {start}-{end} failed: {last}")


def _load_done(done_file):
    if not os.path.exists(done_file):
        return set()
    try:
        return set(int(x) for x in open(done_file).read().split() if x.strip())
    except Exception:
        return set()


def download(url, out, conns=16, retries=5, sha256=None, proxy=None):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    total, ranges = probe(url)
    if total <= 0 or not ranges:
        print(f"[pdl] no range support (size={total}); streaming single connection", flush=True)
        with urllib.request.urlopen(_req(url), timeout=120) as r, open(out, "wb") as f:
            while True:
                buf = r.read(1024 * 1024)
                if not buf:
                    break
                f.write(buf)
    else:
        if len(str(total)) and os.path.exists(out) and os.path.getsize(out) == total:
            pass  # maybe already complete; verify below
        chunk = max(CHUNK_MIN, min(CHUNK_MAX, total // max(conns, 1)))
        ranges_list = [(s, min(s + chunk - 1, total - 1)) for s in range(0, total, chunk)]
        part = out + ".part"
        done_file = out + ".done"
        meta_file = out + ".meta.json"
        meta = {"total": total, "chunk": chunk, "url": url}
        if os.path.exists(meta_file):
            try:
                old = json.load(open(meta_file))
                if old.get("total") != total or old.get("chunk") != chunk:
                    print("[pdl] meta mismatch, restarting", flush=True)
                    if os.path.exists(part):
                        os.remove(part)
                    if os.path.exists(done_file):
                        os.remove(done_file)
            except Exception:
                pass
        json.dump(meta, open(meta_file, "w"))
        if not os.path.exists(part) or os.path.getsize(part) != total:
            with open(part, "wb") as f:
                f.truncate(total)
            if os.path.exists(done_file):
                os.remove(done_file)
        done = _load_done(done_file)
        todo = [(i, s, e) for i, (s, e) in enumerate(ranges_list) if i not in done]
        print(f"[pdl] {os.path.basename(out)}: {total/1048576:.1f} MB, "
              f"{len(ranges_list)} chunks ({len(done)} done, {len(todo)} to go), {conns} conns",
              flush=True)
        if todo:
            t0 = time.time()
            got_bytes = sum(e - s + 1 for i, s, e in todo if i in done)
            lock = threading.Lock()
            done_count = len(done)
            total_todo = len(todo)
            with ThreadPoolExecutor(max_workers=conns) as ex, open(part, "r+b") as f:
                futs = {ex.submit(fetch_chunk, url, s, e, retries, proxy): (i, s, e) for i, s, e in todo}
                for fut in as_completed(futs):
                    i, s, e = futs[fut]
                    data = fut.result()
                    with lock:
                        f.seek(s)
                        f.write(data)
                        f.flush()
                        with open(done_file, "a") as df:
                            df.write(f"{i}\n")
                        done_count += 1
                        got_bytes += len(data)
                        mb = got_bytes / 1048576
                        el = max(time.time() - t0, 0.1)
                        print(f"\r[pdl] {done_count}/{total_todo} chunks  {mb:.0f} MB  "
                              f"{mb/el:.1f} MB/s", end="", flush=True)
            print(flush=True)
        os.replace(part, out)
        for p in (done_file, meta_file):
            try:
                os.remove(p)
            except OSError:
                pass
    if sha256:
        h = hashlib.sha256()
        with open(out, "rb") as f:
            for buf in iter(lambda: f.read(1024 * 1024), b""):
                h.update(buf)
        got = h.hexdigest()
        if got.lower() != sha256.lower():
            raise SystemExit(f"[pdl] sha256 mismatch: {got} != {sha256}")
        print("[pdl] sha256 OK", flush=True)
    print(f"[pdl] saved {out} ({os.path.getsize(out)/1048576:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--conns", type=int, default=16)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--sha256", default=None)
    ap.add_argument("--proxy", default=os.environ.get("PDL_PROXY"))
    a = ap.parse_args()
    download(a.url, a.out, a.conns, a.retries, a.sha256, a.proxy)


if __name__ == "__main__":
    main()
