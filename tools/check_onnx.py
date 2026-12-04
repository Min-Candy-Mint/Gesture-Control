"""Sanity check: does the exported ONNX model match the PyTorch model?

Compares the top-1 detection (class, confidence, box) on a handful of test
images between best.pt and best.onnx, both run through ultralytics.

usage: python tools/check_onnx.py --pt runs/detect/yolo11n_640/weights/best.pt \
                                 --onnx runs/detect/yolo11n_640/weights/best.onnx
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ultra_patch import patch_serial_pool  # noqa: E402

patch_serial_pool()
from ultralytics import YOLO  # noqa: E402


def top1(model, path, imgsz):
    res = model.predict(path, imgsz=imgsz, conf=0.25, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return None
    i = int(res.boxes.conf.argmax())
    return (model.names[int(res.boxes.cls[i])], round(float(res.boxes.conf[i]), 3),
            [round(float(v), 1) for v in res.boxes.xyxy[i].tolist()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="runs/detect/yolo11n_640/weights/best.pt")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    if not args.onnx:
        args.onnx = os.path.splitext(args.pt)[0] + ".onnx"
    pt, onnx = YOLO(args.pt), YOLO(args.onnx)
    img_dir = "data/hagrid_yolo/images/test"
    files = sorted(os.listdir(img_dir))[: args.n]
    ok = 0
    for f in files:
        p = os.path.join(img_dir, f)
        a, b = top1(pt, p, args.imgsz), top1(onnx, p, args.imgsz)
        same = a is not None and b is not None and a[0] == b[0]
        ok += same
        print(f"{f[:16]:18s} pt={a} onnx={b} {'OK' if same else 'DIFF'}")
    print(f"matched {ok}/{len(files)}")


if __name__ == "__main__":
    sys.exit(main())
