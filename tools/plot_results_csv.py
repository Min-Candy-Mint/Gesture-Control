"""Plot training curves from an ultralytics results.csv (fallback for results.png).

ultralytics writes runs/<name>/results.png only at the end of training; if a run
is stopped early this script rebuilds an equivalent figure from results.csv.

usage: python tools/plot_results_csv.py --run yolo11n_640
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {
    "box": "train/box_loss", "cls": "train/cls_loss", "dfl": "train/dfl_loss",
    "vbox": "val/box_loss", "vcls": "val/cls_loss", "vdfl": "val/dfl_loss",
    "p": "metrics/precision(B)", "r": "metrics/recall(B)",
    "m50": "metrics/mAP50(B)", "m95": "metrics/mAP50-95(B)",
}


def read(path):
    with open(path, encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    header = [c.strip() for c in lines[0].split(",")]
    rows = [dict(zip(header, ln.split(","))) for ln in lines[1:]]
    out = {"epoch": []}
    for k in COL.values():
        out[k] = []
    for r in rows:
        try:
            out["epoch"].append(float(r["epoch"]))
            for k in COL.values():
                out[k].append(float(r[k]))
        except (KeyError, ValueError):
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="yolo11n_640")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    path = os.path.join("runs", "detect", args.run, "results.csv")
    d = read(path)
    out = args.out or f"reports/figs/train_curves_{args.run}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), dpi=160)
    ax = axes[0][0]
    for k, lab in (("box", "box"), ("cls", "cls"), ("dfl", "dfl")):
        ax.plot(d["epoch"], d[COL[k]], label=f"train {lab}")
        ax.plot(d["epoch"], d[COL["v" + k]], "--", label=f"val {lab}")
    ax.set_title("losses")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[0][1]
    ax.plot(d["epoch"], d[COL["m50"]], label="mAP50")
    ax.plot(d["epoch"], d[COL["m95"]], label="mAP50-95")
    ax.set_title("validation mAP")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1][0]
    ax.plot(d["epoch"], d[COL["p"]], label="precision")
    ax.plot(d["epoch"], d[COL["r"]], label="recall")
    ax.set_title("precision / recall")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1][1]
    ax.plot(d["epoch"], d[COL["m95"]], color="#d62728")
    ax.set_title("mAP50-95 (fitness driver)")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.25)

    for row in axes:
        for a in row:
            a.set_xlabel("epoch")
    fig.suptitle(f"{args.run} training curves", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
