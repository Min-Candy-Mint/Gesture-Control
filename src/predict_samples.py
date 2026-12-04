"""Render qualitative predictions on the test split (figures for the report).

usage:
    python src/predict_samples.py --weights runs/detect/yolo11n_640/weights/best.pt \
        --n 12 --out reports/figs/pred_grid.jpg
"""
import argparse
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ultra_patch import patch_serial_pool  # noqa: E402

patch_serial_pool()
from ultralytics import YOLO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/yolo11n_640/weights/best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="reports/figs/pred_grid.jpg")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = YOLO(args.weights)
    img_dir = os.path.join("data/hagrid_yolo/images", args.split)
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png")))
    random.Random(args.seed).shuffle(files)
    files = files[: args.n]

    tiles = []
    for f in files:
        p = os.path.join(img_dir, f)
        res = model.predict(p, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        tiles.append(res.plot())
    if not tiles:
        raise SystemExit("no images")
    tw, th = 480, 360
    tiles = [cv2.resize(t, (tw, th)) for t in tiles]
    h, w = th, tw
    cols = min(args.cols, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    grid = np.full((rows * h, cols * w, 3), 32, dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r * h:r * h + t.shape[0], c * w:c * w + t.shape[1]] = t
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, grid)
    print("wrote", args.out, "tiles", len(tiles))


if __name__ == "__main__":
    sys.exit(main())
