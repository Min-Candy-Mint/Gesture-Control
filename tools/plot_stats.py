"""Figure generation for the report: box-size histogram and class distribution."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

CLASSES = ["one", "peace", "fist", "palm", "like", "dislike"]
FIG = "reports/figs"


def collect(root="data/hagrid_yolo"):
    widths, counts = [], {sp: dict.fromkeys(CLASSES, 0) for sp in ("train", "val", "test")}
    for sp in ("train", "val", "test"):
        d = os.path.join(root, "labels", sp)
        for f in os.listdir(d):
            if not f.endswith(".txt"):
                continue
            for line in open(os.path.join(d, f)):
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls = int(parts[0])
                w, h = float(parts[3]), float(parts[4])
                counts[sp][CLASSES[cls]] += 1
                widths.append(w * 640)
    return np.array(widths), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/hagrid_yolo")
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    widths, counts = collect(args.root)
    print("boxes:", len(widths))

    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=160)
    ax.hist(widths, bins=40, color="#4C78A8", edgecolor="white")
    ax.set_xlabel("box width (px, at 640 input)")
    ax.set_ylabel("count")
    ax.set_title("Distribution of hand bounding-box widths")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "box_hist.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=160)
    x = np.arange(len(CLASSES))
    w = 0.26
    for i, sp in enumerate(("train", "val", "test")):
        vals = [counts[sp][c] for c in CLASSES]
        ax.bar(x + (i - 1) * w, vals, w, label=sp)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("boxes")
    ax.set_title("Class distribution per split")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "class_dist.png"))
    plt.close(fig)

    print("wrote", os.path.join(FIG, "box_hist.png"), os.path.join(FIG, "class_dist.png"))


if __name__ == "__main__":
    main()
