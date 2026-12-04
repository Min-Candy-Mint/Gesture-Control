"""Watch the experiment queue and evaluate a run as soon as it finishes.

The queue moves on to the next experiment when the current one ends, so a line
"start <next>" in logs/queue_status.txt is a reliable finish signal.  When it
appears, this script evaluates the finished run on the test split and refreshes
the report, so the numbers are final even if nobody is watching.

usage: python tools/auto_eval.py --run yolo11n_640_neg35 --watch-for yolo11n_416_start? 
       python tools/auto_eval.py --run yolo11n_640_neg35 --next yolo11n_416
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
STATUS = os.path.join("logs", "queue_status.txt")


def run(cmd, log_name):
    env = dict(os.environ, YOLO_CONFIG_DIR=os.path.join(ROOT, ".ultralytics"),
               PYTHONUNBUFFERED="1")
    path = os.path.join("logs", log_name)
    with open(path, "a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"\n===== {time.ctime()} {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)


def imgsz_of(run_name):
    try:
        for line in open(os.path.join("runs", "detect", run_name, "args.yaml"), encoding="utf-8"):
            if line.startswith("imgsz:"):
                return int(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return 640


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name that just finished")
    ap.add_argument("--started-marker", required=True,
                    help="substring that appears in queue_status.txt when the next run starts")
    ap.add_argument("--max-wait-hours", type=float, default=6.0)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    while time.time() - t0 < args.max_wait_hours * 3600:
        try:
            text = open(STATUS, encoding="utf-8", errors="replace").read()
        except FileNotFoundError:
            text = ""
        if args.started_marker in text:
            break
        time.sleep(60)
    else:
        print("wait timed out")
        return 1
    print(f"{args.run}: next run started, evaluating now")

    w = f"runs/detect/{args.run}/weights/best.pt"
    if not os.path.exists(w):
        print("weights missing:", w)
        return 1
    imgsz = imgsz_of(args.run)
    run([PY, "src/evaluate.py", "--weights", w, "--split", "test",
         "--imgsz", str(imgsz), "--bench_imgsz", "640,416",
         "--out", f"reports/eval_{args.run}.json"], f"auto_eval_{args.run}.log")
    run([PY, "tools/fp_rate.py", "--weights", w, "--data", "data/hagrid_yolo",
         "--split", "test", "--imgsz", str(imgsz),
         "--out", f"reports/fp_rate_{args.run}.json"], f"auto_fp_{args.run}.log")
    run([PY, "tools/fp_breakdown.py", "--weights", w, "--data", "data/hagrid_yolo",
         "--split", "test", "--imgsz", str(imgsz),
         "--out", f"reports/fp_breakdown_{args.run}.json"], f"auto_fpbreak_{args.run}.log")
    run([PY, "tools/threshold_sweep.py", "--weights", w, "--data", "data/hagrid_yolo",
         "--split", "test", "--imgsz", str(imgsz),
         "--out", f"reports/threshold_sweep_{args.run}.json"], f"auto_sweep_{args.run}.log")
    run([PY, "tools/summarize.py"], "auto_summarize.log")
    if args.report:
        bundled = os.path.join(os.environ.get("APPDATA", ""),
                               r"tokenworks-desktop-harness\dsh-runtimes\dsh-primary-runtime"
                               r"\dependencies\python\python.exe")
        if os.path.exists(bundled):
            run([bundled, "tools/make_report_docx.py", "--out",
                 "docs/基于目标检测的手势操控_大作业报告.docx"], "auto_report.log")
    print("auto eval done for", args.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
