"""Evaluate a trained detector on the held-out test split and write a report.

usage:
    python src/evaluate.py --weights runs/detect/yolo11n_640/weights/best.pt \
        --split test --out reports/eval_yolo11n_640.json
"""
import argparse
import json
import sys
import os
import statistics
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ultra_patch import patch_serial_pool  # noqa: E402

patch_serial_pool()


def bench(model, imgsz, n=60, conf=0.25, device=0):
    """End-to-end latency on a synthetic frame, CUDA-synchronised."""
    import numpy as np

    frame = (np.random.rand(480, 640, 3) * 255).astype("uint8")
    for _ in range(5):  # warmup
        model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, device=device)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, device=device)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "n": n,
        "mean_ms": round(statistics.mean(times), 2),
        "median_ms": round(times[len(times) // 2], 2),
        "p95_ms": round(times[int(len(times) * 0.95) - 1], 2),
        "fps": round(1000 / statistics.median(times), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/hagrid_yolo/data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001, help="val conf threshold")
    ap.add_argument("--bench_imgsz", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names
    tag = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.weights))))
    m = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                  conf=args.conf, iou=0.7, plots=True, verbose=False, workers=0,
                  project=os.path.join(ROOT, "runs", "val"), name=tag, exist_ok=True)
    box = m.box
    per_class = []
    for i, name in enumerate(names.values() if isinstance(names, dict) else names):
        ap50 = float(box.ap50[i]) if hasattr(box, "ap50") else None
        per_class.append({
            "class": name,
            "precision": round(float(box.p[i]), 4),
            "recall": round(float(box.r[i]), 4),
            "mAP50": round(ap50, 4) if ap50 is not None else None,
            "mAP50_95": round(float(box.ap[i]), 4) if hasattr(box, "ap") else None,
        })
    result = {
        "weights": args.weights,
        "split": args.split,
        "imgsz": args.imgsz,
        "overall": {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50_95": round(float(box.map), 4),
        },
        "per_class": per_class,
        "val_speed_ms": {k: round(float(v), 2) for k, v in m.speed.items()},
    }
    bench_sizes = [int(s) for s in args.bench_imgsz.split(",") if s] or [args.imgsz]
    result["latency"] = {str(s): bench(model, s) for s in bench_sizes}

    out = args.out or os.path.join(
        "reports", "eval_" + os.path.basename(os.path.dirname(os.path.dirname(args.weights))) + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    lines = [f"# Evaluation: {args.weights}", "",
             f"split={args.split} imgsz={args.imgsz} conf={args.conf}", "",
             "| class | P | R | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
    for c in per_class:
        lines.append(f"| {c['class']} | {c['precision']:.3f} | {c['recall']:.3f} | "
                     f"{c['mAP50']:.3f} | {c['mAP50_95']:.3f} |")
    o = result["overall"]
    lines += ["", f"**all**: P={o['precision']:.3f} R={o['recall']:.3f} "
                  f"mAP50={o['mAP50']:.3f} mAP50-95={o['mAP50_95']:.3f}", ""]
    for size, lat in result["latency"].items():
        lines.append(f"- imgsz {size}: {lat['median_ms']} ms median, {lat['fps']} FPS (p95 {lat['p95_ms']} ms)")
    md = out.replace(".json", ".md")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", out, md)


if __name__ == "__main__":
    main()
