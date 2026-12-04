"""Train a YOLO detector on the HaGRID gesture dataset."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))

from ultralytics import YOLO  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ultra_patch import patch_serial_pool  # noqa: E402


def patch_serial_dataset_cache():
    """Serial stand-in for multiprocessing pools (sandbox blocks named pipes)."""
    patch_serial_pool()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/yolo11n.pt")
    ap.add_argument("--data", default="data/hagrid_yolo/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--name", default="yolo11n_640")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="", help="k=v,k=v passthrough args")
    ap.add_argument("--resume-from", default="",
                    help="path to last.pt; continues that run with its saved settings")
    args = ap.parse_args()

    patch_serial_dataset_cache()
    if args.resume_from:
        print("resuming from", args.resume_from)
        model = YOLO(args.resume_from)
        model.train(resume=True)
        print("best weights:", os.path.join("runs/detect", args.name, "weights", "best.pt"))
        return
    kwargs = dict(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, patience=args.patience,
        fraction=args.fraction, optimizer=args.optimizer, lr0=args.lr0,
        seed=args.seed, project=os.path.join(ROOT, "runs", "detect"), name=args.name, exist_ok=True,
        pretrained=True, cos_lr=True, close_mosaic=10, cache=False,
        plots=True, val=True, save_period=-1, deterministic=True,
    )
    if args.extra:
        for kv in args.extra.split(","):
            k, v = kv.split("=", 1)
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
            kwargs[k.strip()] = v
    print("train kwargs:", kwargs)
    model = YOLO(args.model)
    model.train(**kwargs)
    print("best weights:", os.path.join("runs/detect", args.name, "weights", "best.pt"))


if __name__ == "__main__":
    sys.exit(main())
