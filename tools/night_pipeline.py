"""Unattended pipeline: wait for the running baseline, then train the rest and finalise.

Steps
  1. wait until no `src/train.py` process is alive (the baseline run),
  2. run tools/run_queue.py (E2 416 / E4 negative ablation / E3 YOLOv8n),
  3. run tools/finalize.py --report to refresh metrics, ONNX, figures, docx.

usage: python tools/night_pipeline.py [--max-wait-hours 12]
"""
import argparse
import os
import subprocess
import sys
import time

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
LOGS = os.path.join(ROOT, "logs")
os.makedirs(LOGS, exist_ok=True)


def training_alive():
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.info["pid"] == me:
                continue
            cmd = " ".join(p.info["cmdline"] or [])
            if "src/train.py" in cmd.replace("\\", "/"):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def run(cmd, log_name):
    env = dict(os.environ, YOLO_CONFIG_DIR=os.path.join(ROOT, ".ultralytics"),
               PYTHONUNBUFFERED="1")
    path = os.path.join(LOGS, log_name)
    with open(path, "a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"\n===== {time.ctime()} {cmd}\n")
        fh.flush()
        return subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh,
                               stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-wait-hours", type=float, default=12.0)
    ap.add_argument("--poll-seconds", type=int, default=60)
    args = ap.parse_args()

    t0 = time.time()
    while training_alive():
        if (time.time() - t0) / 3600 > args.max_wait_hours:
            print("wait timed out, giving up")
            return 1
        time.sleep(args.poll_seconds)
    print("baseline finished", time.ctime())

    print("launching experiment queue")
    code1 = run([PY, "tools/run_queue.py"], "queue.log")
    print("queue exit", code1)

    print("finalising")
    code2 = run([PY, "tools/finalize.py", "--report"], "finalize.log")
    print("finalize exit", code2)
    return 0 if code1 == 0 and code2 == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
