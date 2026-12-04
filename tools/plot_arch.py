"""Draw a block schematic of the YOLO11n detector used in this project.

Three rows: backbone stages with P3/P4/P5 taps, the PAN neck, and the three
detection scales.  The module list follows the ultralytics summary printed
during training, so the drawing matches the model actually used.

usage: python tools/plot_arch.py [--out reports/figs/arch.png]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# pick a CJK-capable font so Chinese labels render instead of tofu boxes
for _name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "SimSun"):
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

C_BACK = "#DCE9F7"
C_NECK = "#E8F1DC"
C_HEAD = "#FBE7D5"
C_EDGE = "#4A5B6B"


def box(ax, x, y, w, h, text, color, fs=7.0, bold=False):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=0.9, edgecolor=C_EDGE, facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, p1, p2, ls="-", color=C_EDGE):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=0.9,
                                linestyle=ls, shrinkA=1, shrinkB=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/figs/arch.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=170)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---------------- row A: backbone ----------------
    stages = ["Conv\n3->16 s2", "C3k2\nP2", "Conv\n16->32 s2", "C3k2\nP3",
              "Conv\n32->64 s2", "C3k2\nP4", "Conv\n64->128 s2", "C3k2\nP5",
              "SPPF", "C2PSA"]
    n = len(stages)
    x0, w, gap = 0.035, 0.084, 0.0085
    yA, hA = 0.76, 0.13
    taps = {"C3k2\nP3": 3, "C3k2\nP4": 5, "C3k2\nP5": 7}
    ax.text(0.035, 0.955, "Input 640x640x3", fontsize=7.5, color="#333")
    for i, s in enumerate(stages):
        x = x0 + i * (w + gap)
        box(ax, x, yA, w, hA, s, C_BACK, fs=6.4)
        if i:
            arrow(ax, (x - gap, yA + hA / 2), (x, yA + hA / 2))
    ax.text(0.035, 0.915, "Backbone — CSP 主干 + SPPF + C2PSA（2.59 M 参数，6.4 GFLOPs）",
            fontsize=8, color="#2b4a68")

    # tap markers under P3/P4/P5
    tap_x = {}
    for label, idx in taps.items():
        x = x0 + idx * (w + gap)
        tap_x[label[-2:]] = x + w / 2
        ax.plot([x + w / 2], [yA - 0.012], marker="v", color="#b03030", markersize=4)
        ax.text(x + w / 2, yA - 0.045, label[-2:], fontsize=7, color="#b03030",
                ha="center")

    # ---------------- row B: neck ----------------
    yB, hB = 0.44, 0.14
    box(ax, 0.13, yB, 0.74, hB,
        "PAN Neck：自顶向下 Upsample+Concat → 自底向上 Conv(s2)+Concat，C3k2 融合 P3/P4/P5",
        C_NECK, fs=8)
    for k, tx in tap_x.items():
        arrow(ax, (tx, yA - 0.05), (tx, yB + hB), ls="--", color="#b03030")
    ax.text(0.035, 0.62, "multi-scale features", fontsize=7.5, color="#2b4a68")

    # ---------------- row C: heads ----------------
    yC, hC = 0.10, 0.16
    heads = [("Detect P3  80x80\n小目标（手部近景）", 0.12),
             ("Detect P4  40x40\n中目标", 0.40),
             ("Detect P5  20x20\n大目标", 0.68)]
    for text, x in heads:
        box(ax, x, yC, 0.20, hC, text, C_HEAD, fs=7)
        arrow(ax, (x + 0.10, yB), (x + 0.10, yC + hC))
    ax.text(0.12, 0.315, "Head：解耦检测头、anchor-free、TAL 正负样本分配、6 类输出",
            fontsize=8, color="#7a4a20")

    # legend + footnote
    handles = [mpatches.Patch(color=C_BACK, label="backbone"),
               mpatches.Patch(color=C_NECK, label="neck"),
               mpatches.Patch(color=C_HEAD, label="head")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=7.5)
    ax.text(0.035, 0.02, "classes: one / peace / fist / palm / like / dislike",
            fontsize=7.2, color="#444")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
