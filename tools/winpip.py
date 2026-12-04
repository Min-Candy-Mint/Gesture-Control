"""Minimal wheel fetcher for this sandboxed Windows box.

pip's own downloader fails with PermissionError when it re-opens the wheel it
just wrote, so fetch wheels with urllib and hand them to pip with --no-deps.

usage: python tools/winpip.py <pkg> [<pkg> ...] [--spec pkg==1.2.3]
"""
import os
import re
import subprocess
import sys
import urllib.request
from urllib.parse import urljoin

INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
WHEELS = ".wheels"
PY = r".venv\Scripts\python.exe"
PYTAG = ("cp310-cp310", "py3-none-any", "py310-none-any", "abi3", "py3-none")


def index_html(name):
    url = f"{INDEX}/{name.replace('_', '-')}/"
    req = urllib.request.Request(url, headers={"User-Agent": "pip/26"})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")


def version_key(v):
    return tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.]", v)[:4])


def plat_ok_tag(tag):
    return "win_amd64" in tag or "any" in tag


def wheel_ok(fn):
    """True when this wheel provides a module CPython 3.10 / win_amd64 can load."""
    parts = fn[:-4].split("-")
    if len(parts) < 5:
        return False
    py, abi, plat = parts[-3], parts[-2], parts[-1]
    if plat not in ("any", "win_amd64"):
        return False
    if py == "py3" and abi == "none":
        return True
    if not py.startswith("cp"):
        return False
    minor = py[2:]
    if not minor.isdigit():
        return False
    interp = int(minor)  # cp310 -> 310
    if abi in ("cp" + minor, "none"):
        return interp == 310
    if abi == "abi3":  # stable ABI: interpreter must be >= the wheel's tag
        return interp <= 310
    return False


def candidates(name):
    html = index_html(name)
    base = f"{INDEX}/{name.replace('_', '-')}/"
    out = []
    for m in re.finditer(r'href="([^"#]+\.whl)[^"]*"', html):
        href = urljoin(base, m.group(1))
        fn = href.rsplit("/", 1)[-1]
        parts = fn[:-4].split("-")
        if len(parts) < 5:
            continue
        ver, tag = parts[1], "-".join(parts[2:])
        if plat_ok_tag(tag) and wheel_ok(fn):
            out.append((version_key(ver), ver, fn, href))
    out.sort()
    return out


def fetch(name, spec=None):
    cands = candidates(name)
    if not cands:
        print(f"!! no matching wheel for {name}")
        return None
    if spec:
        want = spec.split("==")[-1]
        cands = [c for c in cands if c[1] == want] or cands
        if not cands:
            print(f"!! version {want} not found for {name}")
            return None
    _, ver, fn, href = cands[-1]
    os.makedirs(WHEELS, exist_ok=True)
    dst = os.path.join(WHEELS, fn)
    if not os.path.exists(dst) or os.path.getsize(dst) == 0:
        try:
            data = urllib.request.urlopen(href, timeout=300).read()
        except Exception as e:
            print(f"!! download failed for {fn}: {type(e).__name__} {e}\n   url={href}")
            # try the newest few other candidates before giving up
            for _, v2, fn2, href2 in reversed(cands[:-1]):
                try:
                    data = urllib.request.urlopen(href2, timeout=300).read()
                    fn, dst = fn2, os.path.join(WHEELS, fn2)
                    print(f"   retried with {fn2}")
                    break
                except Exception:
                    continue
            else:
                return None
        with open(dst + ".part", "wb") as fh:
            fh.write(data)
        os.replace(dst + ".part", dst)
    print(f"ok {name} {ver} -> {fn} ({os.path.getsize(dst)/2**20:.1f} MB)")
    return dst


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--spec")]
    specs = {}
    for a in sys.argv[1:]:
        if a.startswith("--spec"):
            s = a.split("=", 1)[1] if "=" in a else None
            if s:
                specs[s.split("==")[0]] = s
    wheels = [w for w in (fetch(a, specs.get(a)) for a in args) if w]
    if not wheels:
        return 1
    env = dict(os.environ, TMP=os.path.abspath(".tmp2"), TEMP=os.path.abspath(".tmp2"))
    cmd = [PY, "-m", "pip", "install", "--no-deps", "--no-cache-dir"] + wheels
    print(" ".join(cmd))
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    sys.exit(main())
