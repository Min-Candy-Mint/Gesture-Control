"""Compare training curves of all runs (mAP50 / mAP50-95 vs epoch).

usage: python tools/plot_runs.py [--out reports/figs/runs_compare.png]
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_csv(path):
    with open(path, encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    header = [c.strip() for c in lines[0].split(",")]
    rows = [dict(zip(header, ln.split(","))) for ln in lines[1:]]
    out = {"epoch": [], "mAP50": [], "mAP50_95": []}
    for r in rows:
        try:
            out["epoch"].append(int(float(r["epoch"])))
            out["mAP50"].append(float(r["metrics/mAP50(B)"]))
            out["mAP50_95"].append(float(r["metrics/mAP50-95(B)"]))
        except (KeyError, ValueError):
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/figs/runs_compare.png")
    args = ap.parse_args()
    runs = {}
    for d in sorted(glob.glob("runs/detect/*")):
        name = os.path.basename(d)
        csv = os.path.join(d, "results.csv")
        if name == "smoke" or not os.path.exists(csv):
            continue
        data = read_csv(csv)
        if data["epoch"]:
            runs[name] = data
    if not runs:
        raise SystemExit("no runs with results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=160)
    for name, d in runs.items():
        axes[0].plot(d["epoch"], d["mAP50"], label=name, linewidth=1.6)
        axes[1].plot(d["epoch"], d["mAP50_95"], label=name, linewidth=1.6)
    axes[0].set_title("mAP50")
    axes[1].set_title("mAP50-95")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print("wrote", args.out, "runs:", list(runs))


if __name__ == "__main__":
    main()
