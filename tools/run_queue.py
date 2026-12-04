"""Run a list of training experiments sequentially (one GPU, so no parallelism).

usage: python tools/run_queue.py
Each entry writes its own log under logs/ and appends a line to logs/queue_status.txt.
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
LOGS = os.path.join(ROOT, "logs")
os.makedirs(LOGS, exist_ok=True)

QUEUE = [
    # name, extra args. 60 epochs cap + patience 12 keeps the whole grid inside
    # one night on a single 8 GB laptop GPU; the baseline run uses the same
    # early-stopping rule, so effective comparisons stay fair.
    # E2: input-resolution trade-off at deployment time.
    ("yolo11n_416", ["--epochs", "60", "--imgsz", "416", "--batch", "48",
                     "--model", "models/yolo11n.pt", "--name", "yolo11n_416",
                     "--patience", "12",
                     "--extra", "cache=ram,close_mosaic=12"]),
    # E4: negative-ratio ablation (35% vs the baseline 15%) to quantify how the
    # rejection class affects the mis-trigger rate measured on the same fixed
    # negative set.  Trains on its own split, is evaluated on the baseline test
    # split so numbers stay comparable.
    ("yolo11n_640_neg35", ["--epochs", "40", "--imgsz", "640", "--batch", "32",
                           "--model", "models/yolo11n.pt",
                           "--data", "data/hagrid_yolo_neg35/data.yaml",
                           "--name", "yolo11n_640_neg35", "--patience", "10",
                           "--extra", "cache=ram,close_mosaic=10"]),
    # E3: architecture comparison (YOLOv8n vs YOLO11n) at the same resolution.
    ("yolov8n_640", ["--epochs", "60", "--imgsz", "640", "--batch", "32",
                     "--model", "models/yolov8n.pt", "--name", "yolov8n_640",
                     "--patience", "12",
                     "--extra", "cache=ram,close_mosaic=12"]),
]


def run(cmd, log_path, cwd=ROOT):
    env = dict(os.environ, YOLO_CONFIG_DIR=os.path.join(ROOT, ".ultralytics"),
               PYTHONUNBUFFERED="1")
    with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
        return subprocess.call(cmd, cwd=cwd, env=env, stdout=fh,
                               stderr=subprocess.STDOUT)


def main():
    status = os.path.join(LOGS, "queue_status.txt")
    for name, args in QUEUE:
        done = os.path.join("runs", "detect", name, "weights", "best.pt")
        if os.path.exists(done):
            print(f"skip {name}: already trained")
            continue
        t0 = time.time()
        with open(status, "a", encoding="utf-8") as fh:
            fh.write(f"start {name} {time.ctime()}\n")
        code = run([PY, "src/train.py"] + args, os.path.join(LOGS, name + ".log"))
        mins = (time.time() - t0) / 60
        line = f"done {name} code={code} {mins:.0f}min {time.ctime()}\n"
        print(line.strip())
        with open(status, "a", encoding="utf-8") as fh:
            fh.write(line)
    with open(status, "a", encoding="utf-8") as fh:
        fh.write("queue finished\n")
    print("queue finished")


if __name__ == "__main__":
    sys.exit(main())
