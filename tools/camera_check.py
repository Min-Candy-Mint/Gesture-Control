"""Diagnose whether the webcam is really delivering images.

Opens the camera with several OpenCV backends, reads a few frames and reports basic
statistics.  A Windows privacy block ("camera blocked" placeholder) produces a flat grey
frame with very low variance, which this script flags explicitly.

usage: python tools/camera_check.py [--index 0]
"""
import argparse
import os
import sys

import cv2
import numpy as np

OUT = "reports/figs"


def frame_stats(frame):
    """Return (mean, std, chroma). Windows' blocked-camera placeholder is a flat grey
    image, so chroma (mean |R-G| + |G-B|) is the reliable discriminator."""
    arr = frame.astype("float32")
    mean = float(arr.mean())
    std = float(arr.std())
    chroma = float((np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()
                    + np.abs(arr[:, :, 1] - arr[:, :, 2]).mean()) / 2.0)
    return mean, std, chroma


def probe(index, backend_name, backend):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        print(f"  {backend_name}: cannot open")
        cap.release()
        return None
    frames = []
    for _ in range(5):
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    if not frames:
        print(f"  {backend_name}: opened but returned no frames")
        return None
    mean, std, chroma = frame_stats(frames[0])
    h, w = frames[0].shape[:2]
    flat = (chroma < 2.0 and std < 20.0)
    print(f"  {backend_name}: {len(frames)} frames {w}x{h}  mean={mean:.1f} std={std:.1f} chroma={chroma:.2f}"
          + ("   <-- 系统占位图（摄像头被拦截/占用）" if flat else "   (看起来是真实画面)"))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"camera_check_{backend_name}.jpg")
    cv2.imwrite(path, frames[0])
    print(f"    snapshot: {path}")
    return {"backend": backend_name, "width": w, "height": h, "mean": mean, "std": std,
            "chroma": chroma, "flat": flat, "snapshot": path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()

    backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]
    results = []
    print(f"probing camera index {args.index}")
    for name, backend in backends:
        r = probe(args.index, name, backend)
        if r:
            results.append(r)

    if not results:
        print("\n结果：一个后端都打不开摄像头。")
        print(" 1) 关闭 Teams / Zoom / 相机 App 等占用摄像头的程序后重试")
        print(" 2) Windows 设置 → 隐私和安全性 → 相机 → 允许桌面应用访问相机（打开）")
        print(" 3) 检查笔记本摄像头的物理遮挡开关（Lenovo 部分机型有 ThinkShutter）")
        return 1

    if all(r["flat"] for r in results):
        print("\n结果：摄像头能打开，但画面是纯灰/无内容的占位图 —— 典型的系统隐私拦截或设备被占用。")
        print(" 处理顺序：")
        print(" 1) Windows 设置 → 隐私和安全性 → 相机 → 打开“相机访问”并允许“桌面应用访问相机”")
        print(" 2) 关闭占用摄像头的程序（Teams/Zoom/相机/浏览器标签）")
        print(" 3) 检查物理遮挡（ThinkPad ThinkShutter 滑盖）")
        print(" 4) 用系统“相机”App 交叉验证：若同样灰屏，则是系统层问题而非本项目问题")
        return 2

    print("\n结果：至少一个后端能拿到真实画面，可以直接跑 src\\demo_mouse.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
