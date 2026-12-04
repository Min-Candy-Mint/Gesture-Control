"""Assemble a synthetic gesture clip from test images (for demo dry-runs).

Builds a video that cycles through the six vocabulary classes a few seconds each,
plus a few out-of-vocabulary frames, so the demo state machine can be exercised
without a camera.

usage: python tools/make_test_clip.py --out data/demo_clip.mp4 --per-class 2
"""
import argparse
import os
import random

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = "data/hagrid_yolo/labels/test"
IMAGES = "data/hagrid_yolo/images/test"


def frames_for(class_id, limit):
    out = []
    for f in sorted(os.listdir(LABELS)):
        if not f.endswith(".txt"):
            continue
        with open(os.path.join(LABELS, f)) as fh:
            line = fh.readline().split()
        if line and int(line[0]) == class_id:
            out.append(os.path.join(IMAGES, f[:-4] + ".jpg"))
    random.shuffle(out)
    return out[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo_clip.mp4")
    ap.add_argument("--per-class", type=int, default=2, help="videos per class")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds per image")
    args = ap.parse_args()

    names = ["one", "peace", "fist", "palm", "like", "dislike"]
    seq = []
    for i, _ in enumerate(names):
        for p in frames_for(i, args.per_class):
            seq.append(p)
    # a few negatives (empty label files) at the end -> "no gesture" segment
    negs = []
    for f in sorted(os.listdir(LABELS)):
        if f.endswith(".txt") and os.path.getsize(os.path.join(LABELS, f)) == 0:
            negs.append(os.path.join(IMAGES, f[:-4] + ".jpg"))
    random.shuffle(negs)
    seq += negs[: args.per_class]
    if not seq:
        raise SystemExit("no images found")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    n = 0
    for path in seq:
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (640, 480))
        if writer is None:
            writer = cv2.VideoWriter(args.out, fourcc, args.fps, (640, 480))
        for _ in range(int(args.hold * args.fps)):
            writer.write(img)
            n += 1
    writer.release()
    print(f"wrote {args.out}: {len(seq)} stills, {n} frames, {n/args.fps:.1f}s")


if __name__ == "__main__":
    main()
