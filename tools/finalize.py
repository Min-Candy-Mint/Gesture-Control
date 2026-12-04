"""Post-training pipeline: evaluate, export ONNX, refresh figures, rebuild report.

Runs every step that only needs finished weights. Safe to re-run: each step
overwrites its own artefacts.

usage: python tools/finalize.py [--skip-onnx] [--report]
"""
import argparse
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
BUNDLED = os.path.expandvars(
    r"%APPDATA%\tokenworks-desktop-harness\dsh-runtimes\dsh-primary-runtime"
    r"\dependencies\python\python.exe")
LOGS = "logs"
os.makedirs(LOGS, exist_ok=True)


def run(cmd, log_name, timeout=None):
    path = os.path.join(LOGS, log_name)
    env = dict(os.environ, YOLO_CONFIG_DIR=os.path.join(ROOT, ".ultralytics"),
               PYTHONUNBUFFERED="1")
    with open(path, "w", encoding="utf-8", errors="replace") as fh:
        code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh,
                               stderr=subprocess.STDOUT, timeout=timeout)
    print(f"  {os.path.basename(log_name)} -> exit {code} ({path})")
    return code


def runs():
    out = []
    for d in sorted(glob.glob("runs/detect/*")):
        name = os.path.basename(d)
        if name == "smoke" or name.startswith("val"):
            continue
        if os.path.exists(os.path.join(d, "weights", "best.pt")):
            out.append(name)
    return out


def run_imgsz(name, default=640):
    """Read the input size a run was trained with, so it is evaluated natively."""
    path = os.path.join("runs", "detect", name, "args.yaml")
    try:
        for line in open(path, encoding="utf-8"):
            if line.startswith("imgsz:"):
                return int(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    names = runs()
    print("runs:", names)
    for name in names:
        w = f"runs/detect/{name}/weights/best.pt"
        imgsz = run_imgsz(name)
        print(f"evaluate {name} (imgsz {imgsz})")
        run([PY, "src/evaluate.py", "--weights", w, "--split", "test",
             "--imgsz", str(imgsz), "--bench_imgsz", "640,416",
             "--out", f"reports/eval_{name}.json"], f"eval_{name}.log")
        print(f"mis-trigger rate {name}")
        run([PY, "tools/fp_rate.py", "--weights", w, "--data", "data/hagrid_yolo",
             "--split", "test", "--imgsz", str(imgsz),
             "--out", f"reports/fp_rate_{name}.json"], f"fp_{name}.log")
        print(f"mis-trigger breakdown {name}")
        run([PY, "tools/fp_breakdown.py", "--weights", w, "--data", "data/hagrid_yolo",
             "--split", "test", "--imgsz", str(imgsz),
             "--out", f"reports/fp_breakdown_{name}.json"], f"fpbreak_{name}.log")
        print(f"threshold sweep {name}")
        run([PY, "tools/threshold_sweep.py", "--weights", w, "--data", "data/hagrid_yolo",
             "--split", "test", "--imgsz", str(imgsz),
             "--out", f"reports/threshold_sweep_{name}.json"], f"sweep_{name}.log")

    if args.skip_onnx:
        pass
    if "yolo11n_640" in names and not args.skip_onnx:
        print("export onnx (yolo11n_640)")
        run([PY, "src/export_onnx.py",
             "--weights", "runs/detect/yolo11n_640/weights/best.pt",
             "--imgsz", "640", "--out", "reports/onnx_bench.json"], "export_onnx.log")
        run([PY, "tools/check_onnx.py",
             "--pt", "runs/detect/yolo11n_640/weights/best.pt"], "check_onnx.log")

    print("figures")
    run([PY, "src/predict_samples.py", "--weights",
         "runs/detect/yolo11n_640/weights/best.pt", "--n", "12", "--cols", "4",
         "--out", "reports/figs/pred_grid.jpg"], "pred_grid.log")
    run([PY, "tools/plot_stats.py"], "plot_stats.log")
    run([PY, "tools/plot_arch.py"], "plot_arch.log")
    for name in names:
        run([PY, "tools/plot_results_csv.py", "--run", name], f"curves_{name}.log")
    run([PY, "tools/plot_runs.py"], "plot_runs.log")
    run([PY, "tools/summarize.py"], "summarize.log")

    if args.report:
        if not os.path.exists(BUNDLED):
            print("bundled python not found, skip report:", BUNDLED)
            return 0
        print("report docx")
        run([BUNDLED, "tools/make_report_docx.py", "--out",
             "docs/基于目标检测的手势操控_大作业报告.docx"], "report.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
