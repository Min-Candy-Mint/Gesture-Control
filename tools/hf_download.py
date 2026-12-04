"""Resumable HTTPS downloader with progress logging.

usage: python tools/hf_download.py <url> <out_path> [--mirror]
"""
import os
import sys
import time
import urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


def download(url, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    have = os.path.getsize(out) if os.path.exists(out) else 0
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length") or 0) + (have if r.status == 206 else 0)
        mode = "ab" if r.status == 206 else "wb"
        if r.status != 206:
            have = 0
        print(f"start {human(have)}/{human(total)} -> {out}", flush=True)
        t0, last = time.time(), 0
        with open(out, mode) as fh:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                have += len(chunk)
                if time.time() - last > 15:
                    last = time.time()
                    rate = have / max(time.time() - t0, 1e-6)
                    print(f"  {human(have)} / {human(total)}  {human(rate)}/s", flush=True)
    print(f"done {human(os.path.getsize(out))} -> {out}", flush=True)


if __name__ == "__main__":
    download(sys.argv[1], sys.argv[2])
