"""Fetch YOLO pretrained weights through reachable mirrors."""
import os
import sys
import urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"

MIRRORS = [
    "https://ghproxy.net/https://github.com/ultralytics/assets/releases/download/{rel}/{name}",
    "https://hf-mirror.com/Ultralytics/{repo}/resolve/main/{name}",
]


def try_url(url, out):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            size = int(r.headers.get("Content-Length") or 0)
            print(f"  [{r.status}] {url[:110]} size={size/2**20:.1f}MB")
            if size < 1_000_000:
                print("   too small, skipping")
                return False
            data = r.read()
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as fh:
            fh.write(data)
        print(f"  saved {out} ({len(data)/2**20:.1f}MB)")
        return True
    except Exception as e:
        print(f"  [ERR] {url[:110]} {type(e).__name__} {str(e)[:70]}")
        return False


def get(name, rel="v8.3.0", repo="YOLO11"):
    out = os.path.join("models", name)
    if os.path.exists(out):
        print(f"already have {out}")
        return True
    print(f"fetching {name}")
    for m in MIRRORS:
        url = m.format(name=name, rel=rel, repo=repo)
        if "Ultralytics/" in m and not name.startswith(("yolo11", "yolov8")):
            continue
        if try_url(url, out):
            return True
    return False


if __name__ == "__main__":
    names = sys.argv[1:] or ["yolo11n.pt"]
    ok = True
    for spec in names:
        name, _, repo = spec.partition(":")
        ok = get(name, repo=repo or "YOLO11") and ok
    print("all ok" if ok else "some failed")
