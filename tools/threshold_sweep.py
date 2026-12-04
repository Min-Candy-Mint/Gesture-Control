"""Confidence-threshold sweep: precision / recall / mis-trigger rate.

The demo runs at a single confidence threshold, so this script quantifies how
that choice trades usable recall against false triggers on negative frames.

usage: python tools/threshold_sweep.py --weights runs/detect/yolo11n_640/weights/best.pt
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ultra_patch import patch_serial_pool  # noqa: E402

patch_serial_pool()
from ultralytics import YOLO  # noqa: E402

THRESHOLDS = [round(0.2 + 0.05 * i, 2) for i in range(13)]  # 0.20 .. 0.80


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def read_gt(path, w, h):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        p = line.split()
        if len(p) != 5:
            continue
        c = int(p[0])
        cx, cy, bw, bh = (float(v) for v in p[1:])
        out.append((c, [(cx - bw / 2) * w, (cy - bh / 2) * h,
                        (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/yolo11n_640/weights/best.pt")
    ap.add_argument("--data", default="data/hagrid_yolo")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model = YOLO(args.weights)
    img_dir = os.path.join(args.data, "images", args.split)
    lab_dir = os.path.join(args.data, "labels", args.split)
    files = [f for f in sorted(os.listdir(img_dir))
             if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    # collect raw detections once at a very low threshold
    dets, gts = {}, {}
    neg_imgs = set()
    for f in files:
        stem = os.path.splitext(f)[0]
        res = model.predict(os.path.join(img_dir, f), imgsz=args.imgsz, conf=0.01,
                            verbose=False)[0]
        h, w = res.orig_shape
        dets[stem] = [(float(res.boxes.conf[i]), int(res.boxes.cls[i]),
                       res.boxes.xyxy[i].tolist()) for i in range(len(res.boxes))]
        gts[stem] = read_gt(os.path.join(lab_dir, stem + ".txt"), w, h)
        if not gts[stem]:
            neg_imgs.add(stem)

    rows = []
    for t in THRESHOLDS:
        tp = fp = fn = 0
        trig = 0
        for stem, dl in dets.items():
            keep = [d for d in dl if d[0] >= t]
            if stem in neg_imgs:
                if keep:
                    trig += 1
                    fp += len(keep)
                continue
            used = set()
            for conf, cls, box in keep:
                best, best_iou = None, 0.5
                for j, (gc, gbox) in enumerate(gts[stem]):
                    if j in used or gc != cls:
                        continue
                    v = iou(box, gbox)
                    if v > best_iou:
                        best, best_iou = j, v
                if best is None:
                    fp += 1
                else:
                    used.add(best)
                    tp += 1
            fn += len(gts[stem]) - len(used)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        rows.append({"conf": t, "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
                     "mis_trigger_pct": round(100.0 * trig / max(len(neg_imgs), 1), 2),
                     "negatives": len(neg_imgs), "tp": tp, "fp": fp, "fn": fn})

    for r in rows:
        print(f"conf>={r['conf']:.2f}  P={r['precision']:.3f} R={r['recall']:.3f} "
              f"F1={r['f1']:.3f}  mis-trigger={r['mis_trigger_pct']:.1f}%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [r["conf"] for r in rows]
        fig, ax1 = plt.subplots(figsize=(6.4, 3.4), dpi=160)
        ax1.plot(xs, [r["precision"] for r in rows], "o-", label="precision")
        ax1.plot(xs, [r["recall"] for r in rows], "s-", label="recall")
        ax1.set_xlabel("confidence threshold")
        ax1.set_ylabel("precision / recall")
        ax1.grid(alpha=0.25)
        ax2 = ax1.twinx()
        ax2.plot(xs, [r["mis_trigger_pct"] for r in rows], "^--", color="#d62728",
                 label="mis-trigger rate (%)")
        ax2.set_ylabel("mis-trigger rate on negatives (%)")
        lines = ax1.get_lines() + ax2.get_lines()
        ax1.legend(lines, [l.get_label() for l in lines], frameon=False, loc="center right")
        fig.tight_layout()
        os.makedirs("reports/figs", exist_ok=True)
        fig.savefig("reports/figs/threshold_sweep.png")
        plt.close(fig)
        print("wrote reports/figs/threshold_sweep.png")
    except Exception as e:
        print("plot skipped:", e)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"weights": args.weights, "negatives": len(neg_imgs), "rows": rows},
                      fh, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
