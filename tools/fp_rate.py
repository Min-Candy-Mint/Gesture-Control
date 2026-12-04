"""False-positive (mis-trigger) rate on negative images.

Negative images are the test-split images whose label file is empty: out-of-
vocabulary gestures (ok, three, call, ...) and no_gesture frames.  A good
rejection class should keep the detection rate here low, while keeping recall on
the six vocabulary classes high.

usage: python tools/fp_rate.py --weights runs/detect/yolo11n_640/weights/best.pt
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/yolo11n_640/weights/best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data/hagrid_yolo")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--confs", default="0.25,0.45,0.60")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lab_dir = os.path.join(args.data, "labels", args.split)
    img_dir = os.path.join(args.data, "images", args.split)
    negs = [f[:-4] + ".jpg" for f in sorted(os.listdir(lab_dir))
            if f.endswith(".txt") and os.path.getsize(os.path.join(lab_dir, f)) == 0]
    model = YOLO(args.weights)
    confs = [float(c) for c in args.confs.split(",")]
    # one pass at the lowest threshold, then count per threshold
    hits = {c: 0 for c in confs}
    n = 0
    for f in negs:
        p = os.path.join(img_dir, f)
        if not os.path.exists(p):
            continue
        res = model.predict(p, imgsz=args.imgsz, conf=min(confs), verbose=False)[0]
        n += 1
        top = float(res.boxes.conf.max()) if res.boxes is not None and len(res.boxes) else 0.0
        for c in confs:
            if top >= c:
                hits[c] += 1
    print(f"weights={args.weights} negatives={n}")
    for c in confs:
        rate = 100.0 * hits[c] / max(n, 1)
        print(f"  conf>={c:.2f}: {hits[c]}/{n} frames trigger ({rate:.1f}%)")
    if args.out:
        import json
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"weights": args.weights, "negatives": n,
                       "conf_rates": {str(c): round(100.0 * hits[c] / max(n, 1), 2)
                                      for c in confs}}, fh, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
