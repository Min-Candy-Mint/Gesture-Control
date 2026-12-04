"""Real-time gesture -> mouse control demo (YOLO detector + gesture state machine).

Gestures (HaGRID vocabulary), mapped to mouse commands:
    one      move the cursor      (hand centre drives the pointer)
    peace    left click           (single shot, 350 ms cooldown)
    fist     press and hold       (drag / select)
    palm     idle                 (releases any pressed button)
    like     scroll up            (repeats while held)
    dislike  scroll down          (repeats while held)

usage:
    python src/demo_mouse.py --weights runs/detect/yolo11n_640/weights/best.pt
    python src/demo_mouse.py --source clip.mp4 --record demo.mp4 --auto-arm
    python src/demo_mouse.py --dry-run            # logic only, no mouse calls

keys: space = arm/disarm, r = recentre pointer, q / esc = quit
"""
import argparse
import ctypes
import os
import sys
import time
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

try:
    import ctypes.wintypes as wt  # noqa: E402
except Exception:  # pragma: no cover - non-Windows
    wt = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ultra_patch import patch_serial_pool  # noqa: E402

patch_serial_pool()
from ultralytics import YOLO  # noqa: E402

COMMANDS = {
    "one": "MOVE",
    "peace": "CLICK",
    "fist": "HOLD",
    "palm": "IDLE",
    "like": "SCROLL UP",
    "dislike": "SCROLL DOWN",
}

# Windows mouse_event / SendInput flags
LEFTDOWN, LEFTUP, RIGHTDOWN, RIGHTUP, WHEEL = 0x02, 0x04, 0x08, 0x10, 0x0800
MOVE, ABSOLUTE = 0x0001, 0x8000
INPUT_MOUSE = 0

TRANSPORTS = ("setcursorpos", "sendinput_abs", "mouse_event_abs",
              "sendinput_rel", "mouse_event_rel")


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("mi", _MOUSEINPUT)]


class WinMouse:
    """Move the pointer through whichever Win32 path the session actually allows.

    Different environments refuse different calls: a secured desktop rejects
    SetCursorPos, an input hook may swallow SendInput, a driver may only accept
    legacy mouse_event, and some filter combinations drop absolute moves while
    relative ones pass.  Rather than betting on one API, each move is verified by
    reading the cursor back, and the first transport that actually moves it is
    remembered.  If it later stops working the wrapper probes again, so closing a
    blocking program while the demo runs starts working by itself.
    """

    def __init__(self, dry_run=False, transport=""):
        self.dry = dry_run
        self.u32 = ctypes.WinDLL("user32", use_last_error=True)
        self.u32.SendInput.argtypes = (ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int)
        self.u32.SendInput.restype = ctypes.c_uint
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
        self.sw = self.u32.GetSystemMetrics(0)
        self.sh = self.u32.GetSystemMetrics(1)
        self.transport = transport or None
        self.fail_streak = 0
        self.last_probe = 0.0
        self.probe_warned = 0

    def pos(self):
        pt = wt.POINT()
        self.u32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

    # ---------- individual transports ----------
    def _send(self, flags, dx=0, dy=0, data=0):
        inp = _INPUT(type=INPUT_MOUSE, mi=_MOUSEINPUT(dx, dy, data, flags, 0, None))
        return self.u32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) == 1

    def _abs(self, x, y):
        return (int(round(x * 65535.0 / max(self.sw - 1, 1))),
                int(round(y * 65535.0 / max(self.sh - 1, 1))))

    def _apply(self, kind, x, y):
        if kind == "setcursorpos":
            return bool(self.u32.SetCursorPos(int(x), int(y)))
        nx, ny = self._abs(x, y)
        if kind == "sendinput_abs":
            return self._send(MOVE | ABSOLUTE, nx, ny)
        if kind == "mouse_event_abs":
            self.u32.mouse_event(MOVE | ABSOLUTE, nx, ny, 0, 0)
            return True
        cx, cy = self.pos()
        dx, dy = int(x - cx), int(y - cy)
        if dx == 0 and dy == 0:
            return True
        if kind == "sendinput_rel":
            return self._send(MOVE, dx, dy)
        if kind == "mouse_event_rel":
            self.u32.mouse_event(MOVE, dx, dy, 0, 0)
            return True
        return False

    def _probe(self, kind, x, y):
        try:
            if not self._apply(kind, x, y):
                return False
        except Exception:
            return False
        time.sleep(0.03)
        got = self.pos()
        return abs(got[0] - x) <= 3 and abs(got[1] - y) <= 3

    # ---------- events ----------
    def _ev(self, flag, data=0):
        if self.transport and self.transport.startswith("sendinput"):
            return self._send(flag, 0, 0, data)
        self.u32.mouse_event(flag, 0, 0, data, 0)
        return True

    def _warn_unavailable(self):
        self.probe_warned += 1
        if self.probe_warned in (1, 5, 20):
            print("[warn] 这个会话里 5 种鼠标注入方式全部无效（沙箱/受保护桌面/输入钩子拦截）。")
            print("       识别与指令显示不受影响；把拦截的程序关掉后会自动恢复，")
            print("       也可以先用 --dry-run 录制演示。")

    # ---------- public API ----------
    def move(self, x, y):
        if self.dry:
            return
        if self.transport is None:
            now = time.time()
            if now - self.last_probe < 1.0:
                return
            self.last_probe = now
            for kind in TRANSPORTS:
                if self._probe(kind, x, y):
                    self.transport = kind
                    print(f"[info] 光标由 {kind} 驱动")
                    self.fail_streak = 0
                    return
            self._warn_unavailable()
            return
        self._apply(self.transport, x, y)
        got = self.pos()
        if abs(got[0] - int(x)) > 6 or abs(got[1] - int(y)) > 6:
            self.fail_streak += 1
            if self.fail_streak >= 5:
                print(f"[info] {self.transport} 失效，重新探测可用方式")
                self.transport = None
                self.fail_streak = 0
        else:
            self.fail_streak = 0

    def down(self):
        if not self.dry:
            self._ev(LEFTDOWN)

    def up(self):
        if not self.dry:
            self._ev(LEFTUP)

    def click(self):
        if not self.dry:
            self._ev(LEFTDOWN)
            self._ev(LEFTUP)

    def wheel(self, delta):
        if not self.dry:
            self._ev(WHEEL, data=delta)


class GestureFilter:
    """Require `need` consecutive frames of the same gesture before switching.

    A majority vote over the window is not enough: alternating two gestures
    (one/peace flicker) still wins 3 of 5 votes.  Requiring a consecutive run
    means a real gesture change costs `need` frames (~0.1 s at 30 FPS), while
    flicker never activates.  The previous stable label is kept through short
    dropouts (hand jitter, one missed detection) and cleared only when the whole
    window is empty.
    """

    def __init__(self, window=5, need=3):
        self.hist = deque(maxlen=window)
        self.need = need
        self.label = None

    def update(self, label):
        self.hist.append(label)
        if label is None:
            if all(h is None for h in self.hist):
                self.label = None
            return self.label
        run = 0
        for h in reversed(self.hist):
            if h == label:
                run += 1
            else:
                break
        if run >= self.need:
            self.label = label
        return self.label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/yolo11n_640/weights/best.pt")
    ap.add_argument("--source", default="0", help="camera index or video path")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.60,
                    help="0.60 balances recall and false triggers, see tools/threshold_sweep.py")
    ap.add_argument("--region", type=float, default=0.0,
                    help="legacy: fraction of the frame border treated as inactive; "
                         "converted to a gain, 0 = use --gain")
    ap.add_argument("--gain", type=float, default=2.0,
                    help="hand travel -> screen travel factor (bigger = the hand moves less "
                         "to cross the screen, so it stays away from the frame border)")
    ap.add_argument("--gain-x", type=float, default=0.0, help="override --gain horizontally")
    ap.add_argument("--gain-y", type=float, default=0.0, help="override --gain vertically")
    ap.add_argument("--edge-margin", type=float, default=0.04,
                    help="when the hand box touches the frame border, freeze the pointer "
                         "instead of following the clipped centre")
    ap.add_argument("--mirror", action="store_true",
                    help="flip the frame horizontally so moving right moves right")
    ap.add_argument("--cursor-alpha", type=float, default=0.35)
    ap.add_argument("--record", default="")
    ap.add_argument("--auto-arm", action="store_true", help="start with control armed")
    ap.add_argument("--dry-run", action="store_true", help="no real mouse events")
    ap.add_argument("--transport", default="",
                    help="force one of: " + ", ".join(TRANSPORTS))
    ap.add_argument("--no-display", action="store_true", help="headless: no imshow window")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names
    mouse = WinMouse(dry_run=args.dry_run, transport=args.transport)
    filt = GestureFilter()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"cannot open source {args.source}")
        return 1

    armed = args.auto_arm
    prev_cmd = None
    fist_down = False
    touches_edge = False
    last_click = 0.0
    last_scroll = 0.0
    cursor = [mouse.sw / 2, mouse.sh / 2]
    if args.region > 0:
        gx = gy = 1.0 / max(1.0 - 2.0 * args.region, 0.05)
    else:
        gx = args.gain_x or args.gain
        gy = args.gain_y or args.gain
    writer = None
    fps, t_prev = 0.0, time.time()
    n = 0

    print(f"screen {mouse.sw}x{mouse.sh} | armed={armed} | dry_run={args.dry_run}")
    warned_flat = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not warned_flat:
            warned_flat = True
            _a = frame.astype("float32")
            chroma = (abs(_a[:, :, 0] - _a[:, :, 1]).mean() + abs(_a[:, :, 1] - _a[:, :, 2]).mean()) / 2
            if chroma < 2.0 and float(_a.std()) < 20.0:
                print("[warn] 摄像头返回的是系统“已拦截”占位图（灰底+锁图标），不是真实画面。")
                print("       Windows 设置 → 蓝牙和其他设备 → 摄像头 → 检查隐私开关/物理遮挡/占用程序；")
                print("       或先用手机拍的视频验证流程：--source 你的视频.mp4")
        n += 1
        h, w = frame.shape[:2]
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                            verbose=False, max_det=5)[0]
        label, conf, box = None, 0.0, None
        if res.boxes is not None and len(res.boxes) > 0:
            order = res.boxes.conf.argsort(descending=True)
            i = int(order[0])
            conf = float(res.boxes.conf[i])
            label = names[int(res.boxes.cls[i])]
            box = res.boxes.xyxy[i].tolist()

        cmd = filt.update(label)
        active = COMMANDS.get(cmd) if cmd else None

        # ---------- control layer ----------
        now = time.time()
        if not armed or active is None:
            if fist_down:
                mouse.up()
                fist_down = False
            if active == "IDLE" and fist_down:
                mouse.up()
                fist_down = False
        if armed and active and box is not None:
            if args.mirror:
                cx = 1.0 - (box[0] + box[2]) / 2 / w
            else:
                cx = (box[0] + box[2]) / 2 / w
            cy = (box[1] + box[3]) / 2 / h
            # gain: keep the hand near the middle of the frame while the pointer
            # crosses the whole screen, so the hand is less likely to be clipped
            if args.region > 0:
                gx = gy = 1.0 / max(1.0 - 2.0 * args.region, 0.05)
            else:
                gx = args.gain_x or args.gain
                gy = args.gain_y or args.gain
            nx = min(max(0.5 + (cx - 0.5) * gx, 0.0), 1.0)
            ny = min(max(0.5 + (cy - 0.5) * gy, 0.0), 1.0)
            tx, ty = nx * (mouse.sw - 1), ny * (mouse.sh - 1)
            # a detection box that touches the frame border is clipped, its centre
            # jumps and would throw the pointer around: hold the previous position
            m = args.edge_margin
            m = 0.0 if m <= 0 else m
            touches_edge = (box[0] <= w * m or box[1] <= h * m
                            or box[2] >= w * (1.0 - m) or box[3] >= h * (1.0 - m))
            if active == "MOVE" and not touches_edge:
                a = args.cursor_alpha
                cursor[0] += a * (tx - cursor[0])
                cursor[1] += a * (ty - cursor[1])
                mouse.move(cursor[0], cursor[1])
            elif active == "CLICK":
                if prev_cmd != "CLICK" and now - last_click > 0.35:
                    mouse.click()
                    last_click = now
            elif active == "HOLD":
                if not fist_down:
                    mouse.down()
                    fist_down = True
            elif active == "IDLE":
                if fist_down:
                    mouse.up()
                    fist_down = False
            elif active in ("SCROLL UP", "SCROLL DOWN"):
                if now - last_scroll > 0.10:
                    mouse.wheel(120 if active == "SCROLL UP" else -120)
                    last_scroll = now
        prev_cmd = active if armed else None

        # ---------- overlay ----------
        fps = 0.85 * fps + 0.15 * (1.0 / max(time.time() - t_prev, 1e-6))
        t_prev = time.time()
        vis = frame.copy()
        # draw the active area that maps onto the whole screen, so the mapping can be
        # adjusted by eye: the hand only needs to move inside this box
        grx = 0.5 / max(gx, 1.0) if args.region <= 0 else args.region
        gry = 0.5 / max(gy, 1.0) if args.region <= 0 else args.region
        cv2.rectangle(vis, (int(w * grx), int(h * gry)),
                      (int(w * (1 - grx)), int(h * (1 - gry))), (110, 110, 110), 1)
        cv2.putText(vis, f"active area  gain={gx:.1f}x{gy:.1f}", (int(w * grx) + 4, int(h * gry) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 110), 1)
        if box is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            color = (0, 220, 0) if armed else (160, 160, 160)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"{label} {conf:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        state = "ARMED" if armed else "DISARMED (space)"
        hint = "  EDGE: 手太靠边，光标已冻结" if (armed and box is not None and touches_edge) else ""
        cv2.putText(vis, f"{state}  cmd={active or '-':<11} {fps:4.1f} FPS{hint}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 255) if armed else (200, 200, 200), 2)
        cv2.putText(vis, "space arm/disarm  r recentre  q quit", (10, vis.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)

        if args.record:
            if writer is None:
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                         20.0, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if not args.no_display:
            try:
                cv2.imshow("gesture mouse", vis)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error:
                # no interactive desktop (remote shell, missing GUI backend):
                # keep running headless instead of crashing mid-demo
                print("[warn] 无法打开显示窗口，已切换为无界面模式（仅录制/统计）")
                args.no_display = True
                key = 255
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                armed = not armed
                print("armed =", armed)
            if key == ord("r"):
                cursor = [mouse.sw / 2, mouse.sh / 2]
                mouse.move(cursor[0], cursor[1])
        if args.max_frames and n >= args.max_frames:
            break

    if fist_down:
        mouse.up()
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"frames={n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
