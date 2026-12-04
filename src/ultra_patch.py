"""Workaround patches for running ultralytics inside this Windows sandbox.

The sandbox denies creation of the named pipes that ``multiprocessing.Pool``
uses, so any ``multiprocessing.pool.ThreadPool`` (it still builds a change
notifier) raises PermissionError.  Ultralytics only uses those pools for
parallel file scanning, so a serial stand-in is functionally equivalent.
"""
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))

ULTRA_MODULES = (
    "ultralytics.data.base",
    "ultralytics.data.dataset",
    "ultralytics.data.build",
    "ultralytics.data.utils",
    "ultralytics.utils",
    "ultralytics",
)


class SerialPool:
    """Minimal stand-in for multiprocessing.pool.ThreadPool."""

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def close(self):
        pass

    def join(self):
        pass

    def imap(self, func, iterable, chunksize=1):
        return map(func, iterable)

    def imap_unordered(self, func, iterable, chunksize=1):
        return map(func, iterable)

    def map(self, func, iterable, chunksize=1):
        return list(map(func, iterable))


def patch_serial_pool():
    """Replace ThreadPool in every loaded ultralytics module."""
    for name in ULTRA_MODULES:
        try:
            importlib.import_module(name)
        except Exception:
            pass
    patched = []
    for name, mod in list(sys.modules.items()):
        if not name.startswith("ultralytics"):
            continue
        if getattr(mod, "ThreadPool", None) is not None:
            setattr(mod, "ThreadPool", SerialPool)
            patched.append(name)
    return patched


if __name__ == "__main__":
    print(patch_serial_pool())
