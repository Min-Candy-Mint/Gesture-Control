"""Unit tests for the demo's temporal filter (no camera or GPU needed).

usage: python tools/test_gesture_filter.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from demo_mouse import GestureFilter  # noqa: E402


def case(name, feed, expect_last, expect_ever):
    f = GestureFilter()
    seen = []
    for label in feed:
        seen.append(f.update(label))
    ok = seen[-1] == expect_last and expect_ever in seen
    print(f"{'PASS' if ok else 'FAIL'} {name}: last={seen[-1]!r} sequence={seen}")
    return ok


def main():
    ok = True
    # stable gesture becomes active after 3 consistent frames
    ok &= case("stable", ["one"] * 5, "one", "one")
    # flicker between two gestures never activates anything stable
    ok &= case("flicker", ["one", "peace"] * 4, None, None)
    # a gesture seen only twice is not enough
    ok &= case("two-votes", [None, "one", "one", None, None], None, None)
    # after activation, transient dropouts keep the last stable label
    ok &= case("hold-through-dropout",
               ["fist"] * 4 + [None, None] + ["fist"] * 3, "fist", "fist")
    # silence for a whole window clears the label
    ok &= case("clear", ["palm"] * 4 + [None] * 6, None, "palm")
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
