"""Check whether the pointer is confined to a small rectangle.

A window can call ClipCursor, in which case SetCursorPos returns failure for any
target outside the clip and SendInput moves are silently clamped.  That looks
exactly like "injection is refused even though the cursor is visible".

usage: python tools/pointer_clip_check.py
"""
import ctypes
import ctypes.wintypes as wt
import time

u32 = ctypes.WinDLL("user32", use_last_error=True)


class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


def pos():
    pt = wt.POINT()
    u32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def clip_rect():
    r = RECT()
    if not u32.GetClipCursor(ctypes.byref(r)):
        return None
    return (r.left, r.top, r.right, r.bottom)


def try_move(x, y):
    before = pos()
    ok = bool(u32.SetCursorPos(x, y))
    time.sleep(0.12)
    after = pos()
    moved = abs(after[0] - x) <= 2 and abs(after[1] - y) <= 2
    print(f"  -> ({x},{y}) returned={ok} cursor={after} moved={moved}")
    u32.SetCursorPos(*before)
    return moved


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    sw, sh = u32.GetSystemMetrics(0), u32.GetSystemMetrics(1)
    print(f"screen      : {sw}x{sh}")
    print(f"cursor      : {pos()}")
    r = clip_rect()
    if r:
        print(f"clip rect   : {r}  ({r[2]-r[0]}x{r[3]-r[1]})")
        if (r[2] - r[0]) < sw or (r[3] - r[1]) < sh:
            print("  <-- 指针被限制在这个小矩形里（某程序调用了 ClipCursor）")
        else:
            print("  (等于整屏，没有限制)")
    else:
        print("clip rect   : <GetClipCursor failed>")

    print("尝试移动：")
    results = []
    if r:
        results.append(try_move((r[0] + r[2]) // 2, (r[1] + r[3]) // 2))
    results.append(try_move(sw // 2, sh // 2))
    results.append(try_move(20, 20))

    if any(results):
        print("\n结论：至少一个目标点能移动，说明注入可用；之前的“失败”可能是目标点在限制区外。")
        return 0
    print("\n结论：所有目标点都无法移动。若 clip rect 是整屏，则是系统级输入拦截")
    print("（安全软件输入保护 / BlockInput / 受保护会话），可尝试管理员权限终端或关闭输入保护。")
    return 1


if __name__ == "__main__":
    main()
