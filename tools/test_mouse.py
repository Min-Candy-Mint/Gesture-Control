"""Report which mouse-injection transport this session actually accepts.

The demo moves the pointer through whichever Win32 path works (SetCursorPos,
SendInput absolute/relative, mouse_event absolute/relative) and verifies each move by
reading the cursor back.  This script reports the probe result for every transport,
so a "the pointer does not move" report can point at the missing piece.

usage: python tools/test_mouse.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from demo_mouse import TRANSPORTS, WinMouse  # noqa: E402


def main():
    mouse = WinMouse()
    print(f"screen {mouse.sw}x{mouse.sh}")
    print(f"cursor {mouse.pos()}")
    ok = []
    for kind in TRANSPORTS:
        target = (mouse.sw // 2, mouse.sh // 2)
        worked = mouse._probe(kind, *target)
        print(f"  {kind:16s} -> {'OK' if worked else 'refused'}   (target {target[0]},{target[1]}, cursor {mouse.pos()})")
        if worked:
            ok.append(kind)
        mouse.u32.SetCursorPos(40, 40)

    print()
    if ok:
        print("可用方式：" + ", ".join(ok))
        print("直接运行 src\\demo_mouse.py 即可；也可以加 --transport " + ok[0] + " 固定使用它。")
        return 0
    print("这个会话拒绝全部 5 种注入方式（沙箱 / 受保护桌面 / 输入钩子）。")
    print("处理建议：")
    print(" 1) 退出直播 / 游戏助手 / 远程控制 / 录屏类程序后重试（它们的全局输入钩子会吞掉模拟事件）")
    print(" 2) 试试管理员权限的 PowerShell")
    print(" 3) 先用 --dry-run 录制演示视频，识别与指令显示不受影响")
    return 1


if __name__ == "__main__":
    sys.exit(main())
