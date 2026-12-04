"""Export a trained detector to ONNX and benchmark it with onnxruntime.

usage:
    python src/export_onnx.py --weights runs/detect/yolo11n_640/weights/best.pt --imgsz 640
"""
import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ultra_patch import patch_serial_pool  # noqa: E402

patch_serial_pool()
from ultralytics import YOLO  # noqa: E402


def bench_onnx(path, imgsz, n=60):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CUDAExecutionProvider",
                                                 "CPUExecutionProvider"])
    providers = sess.get_providers()
    name = sess.get_inputs()[0].name
    x = np.random.rand(1, 3, imgsz, imgsz).astype("float32")
    for _ in range(5):
        sess.run(None, {name: x})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {
        "providers": providers,
        "median_ms": round(ts[len(ts) // 2], 2),
        "p95_ms": round(ts[int(len(ts) * 0.95) - 1], 2),
        "fps": round(1000 / ts[len(ts) // 2], 1),
        "mean_ms": round(statistics.mean(ts), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/yolo11n_640/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--out", default="reports/onnx_bench.json")
    args = ap.parse_args()

    model = YOLO(args.weights)
    path = model.export(format="onnx", imgsz=args.imgsz, opset=17,
                        simplify=False, half=args.half, dynamic=False)
    size_mb = os.path.getsize(path) / 2 ** 20
    print(f"exported {path} ({size_mb:.1f} MB)")
    result = {"weights": args.weights, "onnx": str(path), "imgsz": args.imgsz,
              "size_mb": round(size_mb, 2), "bench": bench_onnx(path, args.imgsz)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.exit(main())
