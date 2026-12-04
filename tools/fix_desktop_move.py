"""Try to move the pointer after explicitly attaching to the input desktop.

Sometimes a shell is started on a desktop that is not the current input desktop, so
SetCursorPos fails and SendInput is silently dropped.  This script opens the input
desktop, attaches the calling thread to it, retries the move, then reports what changed.

usage: python tools/fix_desktop_move.py [--x 100] [--y 100]
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import os
import time

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
u32 = ctypes.WinDLL("user32", use_last_error=True)
u32.OpenInputDesktop.restype = wt.HANDLE
u32.GetThreadDesktop.restype = wt.HANDLE
u32.GetProcessWindowStation.restype = wt.HANDLE
k32.GetCurrentThreadId.restype = wt.DWORD

MOVE, ABSOLUTE = 0x0001, 0x8000
INPUT_MOUSE = 0
DESKTOP_ALL = 0x01FF


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]


class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("mi", MOUSEINPUT)]


u32.SendInput.argtypes = (ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int)
u32.SendInput.restype = ctypes.c_uint


def desktop_name(handle):
    if not handle:
        return f"<null err={ctypes.get_last_error()}>"
    buf = ctypes.create_unicode_buffer(260)
    need = wt.DWORD()
    ok = u32.GetUserObjectInformationW(handle, 2, buf, ctypes.sizeof(buf), ctypes.byref(need))
    return buf.value if ok else f"<err={ctypes.get_last_error()}>"


def pos():
    pt = wt.POINT()
    u32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def try_move(x, y):
    before = pos()
    ctypes.set_last_error(0)
    ok = bool(u32.SetCursorPos(x, y))
    err = ctypes.get_last_error()
    time.sleep(0.15)
    mid = pos()
    moved = abs(mid[0] - x) <= 2 and abs(mid[1] - y) <= 2
    print(f"  SetCursorPos({x},{y}) returned={ok} err={err} at={mid} moved={moved}")
    if not moved:
        sw, sh = u32.GetSystemMetrics(0), u32.GetSystemMetrics(1)
        inp = INPUT(type=INPUT_MOUSE,
                    mi=MOUSEINPUT(int(round(x * 65535 / max(sw - 1, 1))),
                                  int(round(y * 65535 / max(sh - 1, 1))), 0, MOVE | ABSOLUTE, 0, None))
        n = u32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        time.sleep(0.15)
        mid2 = pos()
        print(f"  SendInput absolute returned={n} at={mid2}")
        moved = abs(mid2[0] - x) <= 2 and abs(mid2[1] - y) <= 2
    try:
        u32.SetCursorPos(*before)
    except Exception:
        pass
    return moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=int, default=200)
    ap.add_argument("--y", type=int, default=200)
    args = ap.parse_args()

    if hasattr(ctypes, "windll"):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    print(f"thread desktop before: {desktop_name(u32.GetThreadDesktop(k32.GetCurrentThreadId()))}")
    desk = u32.OpenInputDesktop(0, False, DESKTOP_ALL)
    print(f"input desktop       : {desktop_name(desk)}")

    print("before attaching:")
    ok_before = try_move(args.x, args.y)

    if desk:
        if u32.SetThreadDesktop(desk):
            print("attached the thread to the input desktop")
        else:
            print(f"SetThreadDesktop failed err={ctypes.get_last_error()}")
        print("after attaching:")
        ok_after = try_move(args.x, args.y)
    else:
        print("cannot open the input desktop, skipping the attach experiment")
        ok_after = False

    if ok_after:
        print("\n结论：attach 到输入桌面后可以移动光标 —— 你的终端原本在别的桌面上，"
              "demo 里同样需要先 OpenInputDesktop + SetThreadDesktop 再注入。")
        return 0
    if ok_before:
        print("\n结论：不 attach 也能移动鼠标。")
        return 0
    print("\n结论：attach 之后依然无法移动，属于系统级输入拦截（受保护会话/安全软件输入保护）。")
    return 1


if __name__ == "__main__":
    main()
