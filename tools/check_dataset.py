"""Dataset QA for the built YOLO gesture set: counts, box sanity, leakage, stats.

usage: python tools/check_dataset.py [--root data/hagrid_yolo]
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

IMG_EXT = (".jpg", ".jpeg", ".png")


def read_labels(root, split):
    lab_dir = os.path.join(root, "labels", split)
    out = {}
    for f in os.listdir(lab_dir):
        if not f.endswith(".txt"):
            continue
        stem = f[:-4]
        rows = []
        with open(os.path.join(lab_dir, f)) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 5:
                    rows.append([float(v) for v in parts])
        out[stem] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/hagrid_yolo")
    ap.add_argument("--out", default="reports/dataset_stats.json")
    args = ap.parse_args()
    root = args.root

    names = {}
    yaml = os.path.join(root, "data.yaml")
    in_names = False
    for line in open(yaml, encoding="utf-8"):
        if line.strip().startswith("names:"):
            in_names = True
            continue
        if in_names and ":" in line:
            k, v = line.split(":", 1)
            names[int(k.strip())] = v.strip()
    print("classes:", names)

    stats = {"classes": names, "splits": {}}
    problems = []
    box_sizes = defaultdict(list)
    stems_by_split = {}
    for split in ("train", "val", "test"):
        labels = read_labels(root, split)
        imgs = [f for f in os.listdir(os.path.join(root, "images", split))
                if f.lower().endswith(IMG_EXT)]
        stems = {os.path.splitext(f)[0] for f in imgs}
        stems_by_split[split] = stems
        missing = stems - set(labels)
        extra = set(labels) - stems
        if missing:
            problems.append(f"{split}: {len(missing)} images without label file")
        if extra:
            problems.append(f"{split}: {len(extra)} label files without image")
        cnt = Counter()
        neg = 0
        for stem, rows in labels.items():
            if not rows:
                neg += 1
            for r in rows:
                cls = int(r[0])
                cnt[names.get(cls, cls)] += 1
                box_sizes[names.get(cls, cls)].append((r[3], r[4]))
                if not (0 <= r[1] <= 1 and 0 <= r[2] <= 1 and 0 < r[3] <= 1 and 0 < r[4] <= 1):
                    problems.append(f"{split}/{stem}: box out of range {r}")
                if r[3] * 640 < 8 or r[4] * 640 < 8:
                    problems.append(f"{split}/{stem}: tiny box {r[3]*640:.1f}x{r[4]*640:.1f}px")
        stats["splits"][split] = {"images": len(imgs), "boxes": sum(cnt.values()),
                                  "negatives": neg, "per_class": dict(cnt)}
        print(f"{split}: images={len(imgs)} boxes={sum(cnt.values())} "
              f"negatives={neg} per_class={dict(cnt)}")

    leak = (stems_by_split["train"] & stems_by_split["val"]) | \
           (stems_by_split["train"] & stems_by_split["test"]) | \
           (stems_by_split["val"] & stems_by_split["test"])
    if leak:
        problems.append(f"{len(leak)} image stems present in more than one split")

    stats["problems"] = problems[:50]
    stats["problem_count"] = len(problems)
    print(f"problems: {len(problems)}")
    for p in problems[:10]:
        print("  -", p)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)

    with open(os.path.join("reports", "box_size_stats.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "n", "w_px_median", "h_px_median", "w_px_p10", "w_px_p90"])
        for cls, vals in sorted(box_sizes.items()):
            ws = sorted(v[0] * 640 for v in vals)
            hs = sorted(v[1] * 640 for v in vals)
            w.writerow([cls, len(vals), round(ws[len(ws) // 2], 1), round(hs[len(hs) // 2], 1),
                        round(ws[int(len(ws) * 0.1)], 1), round(ws[int(len(ws) * 0.9) - 1], 1)])
    print("wrote", args.out, "and reports/box_size_stats.csv")


if __name__ == "__main__":
    main()
