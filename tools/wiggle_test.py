"""Watch whether the pointer can be moved, once per second, for a while.

Use it while you close or stop a suspect program: as soon as the pointer starts
moving, the terminal prints MOVED instead of no, which identifies the culprit.

usage: python tools/wiggle_test.py [--seconds 60]
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import time

u32 = ctypes.WinDLL("user32", use_last_error=True)


def pos():
    pt = wt.POINT()
    u32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=60)
    args = ap.parse_args()
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    sw, sh = u32.GetSystemMetrics(0), u32.GetSystemMetrics(1)
    print(f"屏幕 {sw}x{sh}，每 0.5 秒试着把光标在左/右两个点之间搬一次，持续 {args.seconds} 秒")
    print("现在去关掉/停止可疑程序，看到 MOVED 就说明找到它了（Ctrl+C 结束）")

    targets = [(sw // 4, sh // 2), (sw * 3 // 4, sh // 2)]
    start = time.time()
    moved_ever = False
    while time.time() - start < args.seconds:
        x, y = targets[int(time.time() * 2) % 2]
        before = pos()
        ok = bool(u32.SetCursorPos(x, y))
        time.sleep(0.12)
        after = pos()
        moved = abs(after[0] - x) <= 2 and abs(after[1] - y) <= 2
        moved_ever = moved_ever or moved
        print(f"{time.strftime('%H:%M:%S')} target=({x},{y}) returned={ok} cursor={after} "
              f"{'MOVED' if moved else 'no'}", flush=True)
        if not moved and before != after:
            pass
        time.sleep(0.38)
    print("MOVED 至少一次" if moved_ever else "全程都不能移动")
    return 0 if moved_ever else 1


if __name__ == "__main__":
    raise SystemExit(main())
