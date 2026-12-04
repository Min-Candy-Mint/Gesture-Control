"""Break down false positives on negative images by predicted class.

The control layer treats a mis-detected `palm` as harmless (it maps to IDLE),
so the share of palm among false positives decides how much of the measured
mis-trigger rate actually reaches the mouse.

usage: python tools/fp_breakdown.py --weights runs/detect/yolo11n_640/weights/best.pt
"""
import argparse
import os
import sys
from collections import Counter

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
    ap.add_argument("--data", default="data/hagrid_yolo")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.60)
    ap.add_argument("--device", default="cpu", help="cpu avoids fighting a running training job")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lab = os.path.join(args.data, "labels", args.split)
    img = os.path.join(args.data, "images", args.split)
    negs = [f[:-4] + ".jpg" for f in sorted(os.listdir(lab))
            if f.endswith(".txt") and os.path.getsize(os.path.join(lab, f)) == 0]
    model = YOLO(args.weights)
    counter = Counter()
    triggered = 0
    n = 0
    for f in negs:
        p = os.path.join(img, f)
        if not os.path.exists(p):
            continue
        res = model.predict(p, imgsz=args.imgsz, conf=args.conf, device=args.device,
                            verbose=False)[0]
        n += 1
        if res.boxes is not None and len(res.boxes):
            triggered += 1
            i = int(res.boxes.conf.argmax())
            counter[model.names[int(res.boxes.cls[i])]] += 1
    print(f"negatives={n} triggered={triggered} ({100*triggered/max(n,1):.1f}%) at conf>={args.conf}")
    for cls, c in counter.most_common():
        print(f"  {cls:8s} {c:3d}  {100*c/max(triggered,1):.0f}% of triggers")
    if args.out:
        import json
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"weights": args.weights, "negatives": n, "triggered": triggered,
                       "conf": args.conf, "by_class": dict(counter),
                       "benign_share_pct": round(100 * counter.get("palm", 0) / max(triggered, 1), 1)},
                      fh, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
