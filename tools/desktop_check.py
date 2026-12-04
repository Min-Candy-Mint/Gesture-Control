"""Report which Windows desktop/session this shell is attached to.

Mouse injection silently does nothing when the process is not on the interactive
desktop (different session, secure desktop, lower integrity token).  This script prints
exactly those facts so a "SendInput succeeds but the pointer does not move" report can be
explained instead of guessed.

usage: python tools/desktop_check.py
"""
import ctypes
import ctypes.wintypes as wt

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
u32 = ctypes.WinDLL("user32", use_last_error=True)
adv = ctypes.WinDLL("advapi32", use_last_error=True)

k32.WTSGetActiveConsoleSessionId.restype = wt.DWORD
k32.GetCurrentProcess.restype = wt.HANDLE
k32.GetCurrentThreadId.restype = wt.DWORD
u32.GetProcessWindowStation.restype = wt.HANDLE
u32.OpenInputDesktop.restype = wt.HANDLE
adv.OpenProcessToken.argtypes = (wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE))


class SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wt.DWORD)]


def obj_name(handle):
    if not handle:
        return f"<null, err={ctypes.get_last_error()}>"
    buf = ctypes.create_unicode_buffer(260)
    need = wt.DWORD()
    ok = u32.GetUserObjectInformationW(handle, 2, buf, ctypes.sizeof(buf), ctypes.byref(need))
    return buf.value if ok else f"<err={ctypes.get_last_error()}>"


def integrity_level():
    token = wt.HANDLE()
    if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
        return f"<OpenProcessToken err={ctypes.get_last_error()}>"
    buf = ctypes.create_string_buffer(128)
    need = wt.DWORD()
    if not adv.GetTokenInformation(token, 25, buf, ctypes.sizeof(buf), ctypes.byref(need)):
        return f"<GetTokenInformation err={ctypes.get_last_error()}>"
    sa = ctypes.cast(buf, ctypes.POINTER(SID_AND_ATTRIBUTES)).contents
    sid = ctypes.cast(sa.Sid, ctypes.POINTER(ctypes.c_ubyte))
    count = sid[1]
    subs = [sid[8 + i] for i in range(count)]
    rid = subs[-1] if subs else -1
    return {0: "Untrusted(0)", 4096: "Low(4096)", 8192: "Medium(8192)",
            12288: "High(12288)", 16384: "System(16384)"}.get(rid, f"rid={rid}")


def main():
    pid = k32.GetCurrentProcessId()
    sess = wt.DWORD()
    k32.ProcessIdToSessionId(pid, ctypes.byref(sess))
    active = int(k32.WTSGetActiveConsoleSessionId())
    same = (active != 0xFFFFFFFF and active == sess.value)

    print(f"process id      : {pid}")
    print(f"process session : {int(sess.value)}")
    print(f"active console  : {active if active != 0xFFFFFFFF else 'none'}"
          f"   {'(same session)' if same else '(DIFFERENT session!)'}")
    print(f"window station  : {obj_name(u32.GetProcessWindowStation())}")
    print(f"thread desktop  : {obj_name(u32.GetThreadDesktop(k32.GetCurrentThreadId()))}")
    desk = u32.OpenInputDesktop(0, False, 0x0100)  # DESKTOP_SWITCHDESKTOP
    print(f"input desktop   : {obj_name(desk) if desk else '<cannot open>'}")
    print(f"integrity level : {integrity_level()}")
    print()
    print("判断标准：session 相同、window station 为 WinSta0、desktop 为 Default、")
    print("integrity 为 Medium(8192)、input desktop 能打开 => 正常交互桌面。")
    print("任一不符 => 先把终端换到你自己的桌面会话，不要在代理/服务/远程会话里跑。")


if __name__ == "__main__":
    main()
