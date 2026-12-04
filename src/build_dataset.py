"""Build a YOLO detection dataset from the HaGRID 30k sample.

subcommands
    inspect : unzip and report what is inside
    build   : filter classes, write YOLO labels, subject-independent split

The sample ships one parquet table: columns bboxes (normalized [x, y, w, h]),
labels, leading_hand, user_id, plus the image bytes or an image path column.
"""
import argparse
import json
import os
import zipfile
from collections import Counter, defaultdict

import pyarrow.parquet as pq

RAW_ZIP = "data/raw/hagrid30k.zip"
RAW_DIR = "data/raw/hagrid30k"

# gesture vocabulary -> mouse command (kept in one place for training + demo)
CLASSES = ["one", "peace", "fist", "palm", "like", "dislike"]
COMMANDS = {
    "one": "MOVE cursor",
    "peace": "LEFT CLICK",
    "fist": "HOLD / DRAG",
    "palm": "IDLE (stop)",
    "like": "SCROLL UP",
    "dislike": "SCROLL DOWN",
}


def unzip_if_needed():
    marker = os.path.join(RAW_DIR, ".extracted")
    if os.path.exists(marker):
        return
    os.makedirs(RAW_DIR, exist_ok=True)
    with zipfile.ZipFile(RAW_ZIP) as zf:
        zf.extractall(RAW_DIR)
    open(marker, "w").close()


def find_parquets():
    out = []
    for root, _, files in os.walk(RAW_DIR):
        for f in files:
            if f.endswith(".parquet"):
                out.append(os.path.join(root, f))
    return sorted(out)


def find_images_root():
    """Return the directory that holds the jpg files."""
    best, best_n = RAW_DIR, 0
    for root, _, files in os.walk(RAW_DIR):
        n = sum(1 for f in files if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if n > best_n:
            best, best_n = root, n
    return best, best_n


def cmd_inspect(_):
    unzip_if_needed()
    print("hidden entries:", sorted(os.listdir(RAW_DIR))[:10])
    for root, dirs, files in os.walk(RAW_DIR):
        rel = os.path.relpath(root, RAW_DIR)
        if rel.count(os.sep) > 1:
            continue
        n_img = sum(1 for f in files if f.lower().endswith((".jpg", ".png", ".jpeg")))
        print(f"  {rel}: {len(files)} files ({n_img} images) sample={files[:3]}")
    for p in find_parquets():
        t = pq.read_table(p)
        print(f"\nparquet {p}: rows={t.num_rows}")
        print("  columns:", t.column_names)
        print("  schema:", t.schema)
        d = t.slice(0, 2).to_pylist()
        for row in d:
            print("  row:", {k: (str(v)[:70]) for k, v in row.items() if k != "image"})


def cmd_build(args):
    unzip_if_needed()
    parqs = find_parquets()
    if not parqs:
        raise SystemExit("no parquet annotation file found")
    tables = [pq.read_table(p) for p in parqs]
    rows = []
    for t in tables:
        rows.extend(t.to_pylist())
    print(f"loaded {len(rows)} annotation rows")

    img_root, n_img = find_images_root()
    print(f"images root: {img_root} ({n_img} images)")

    img_index = {}
    for root, _, files in os.walk(RAW_DIR):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                img_index[os.path.splitext(f)[0]] = os.path.join(root, f)
    print(f"image index size: {len(img_index)}")

    cls_id = {c: i for i, c in enumerate(CLASSES)}
    records, missing = [], 0
    for r in rows:
        key = str(r.get("__index_level_0__") or r.get("image_id") or r.get("id") or "").strip()
        path = img_index.get(key) or img_index.get(os.path.splitext(key)[0])
        if path is None:
            missing += 1
            continue
        labels = r.get("labels") or []
        bboxes = r.get("bboxes") or []
        user = str(r.get("user_id") or "unknown")
        if isinstance(labels, str):
            labels = [labels]
        kept = []
        for lab, bb in zip(labels, bboxes):
            if lab in cls_id and bb is not None and len(bb) == 4:
                kept.append((cls_id[lab], lab, [float(v) for v in bb]))
        records.append({"path": path, "user": user, "boxes": kept,
                        "raw_labels": list(labels), "n_raw": len(list(bboxes))})
    print(f"matched {len(records)} images to annotations, {missing} rows without image file")
    print("raw label histogram:", Counter(
        lab for r in records for lab in r["raw_labels"]).most_common(20))

    # ---- subject-independent split -------------------------------------
    users = sorted({r["user"] for r in records})
    import random
    rng = random.Random(args.seed)
    rng.shuffle(users)
    n_u = len(users)
    n_val = max(1, int(round(n_u * 0.1)))
    n_test = max(1, int(round(n_u * 0.1)))
    test_u = set(users[:n_test])
    val_u = set(users[n_test:n_test + n_val])
    split_of_user = {u: ("test" if u in test_u else "val" if u in val_u else "train")
                     for u in users}
    print(f"users={n_u} train={n_u-n_val-n_test} val={n_val} test={n_test}")

    # ---- pick which images to keep ------------------------------------
    # positives: every in-vocabulary gesture, capped per class per split
    # negatives: gestures outside the vocabulary + no_gesture, subsampled to
    #            neg_ratio of the split so the model does not collapse to "empty"
    out_root = args.out
    for sub in ("images", "labels"):
        for sp in ("train", "val", "test"):
            os.makedirs(os.path.join(out_root, sub, sp), exist_ok=True)

    import random as _random
    rng2 = _random.Random(args.seed + 1)
    keep, pos_cnt, neg_cnt = {}, defaultdict(Counter), Counter()
    for r in records:
        sp = split_of_user[r["user"]]
        if not r["boxes"]:
            keep[id(r)] = True          # decide negative subsampling later
            neg_cnt[sp] += 1
            continue
        primary = r["boxes"][0][1]
        if args.cap and pos_cnt[sp][primary] >= args.cap:
            keep[id(r)] = False
            continue
        pos_cnt[sp][primary] += 1
        keep[id(r)] = True

    neg_pool = defaultdict(list)
    for r in records:
        sp = split_of_user[r["user"]]
        if not r["boxes"] and keep.get(id(r)):
            neg_pool[sp].append(id(r))
    target_neg = {}
    for sp in ("train", "val", "test"):
        n_pos = sum(pos_cnt[sp].values())
        target_neg[sp] = int(round(args.neg_ratio * n_pos / max(1e-6, 1 - args.neg_ratio)))
        pool = neg_pool[sp]
        rng2.shuffle(pool)
        chosen = set(pool[:target_neg[sp]])
        for rid in pool:
            keep[rid] = rid in chosen

    import shutil
    per_class = defaultdict(Counter)
    written = Counter()
    for r in records:
        if not keep.get(id(r)):
            continue
        sp = split_of_user[r["user"]]
        stem = os.path.splitext(os.path.basename(r["path"]))[0]
        stem = f"{stem}_{abs(hash(r['user'])) % 10000:04d}"
        dst_img = os.path.join(out_root, "images", sp, stem + ".jpg")
        if not os.path.exists(dst_img):
            shutil.copyfile(r["path"], dst_img)
        lines = []
        for cid, lab, (x, y, w, h) in r["boxes"]:
            cx, cy = x + w / 2, y + h / 2
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        with open(os.path.join(out_root, "labels", sp, stem + ".txt"), "w") as fh:
            fh.write("\n".join(lines))
        written[sp] += 1
        if lines:
            for cid, lab, _ in r["boxes"]:
                per_class[sp][lab] += 1
        else:
            per_class[sp]["no_gesture"] += 1

    names = {c: c for c in CLASSES}
    yaml_path = os.path.join(out_root, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write(f"path: {os.path.abspath(out_root)}\n")
        fh.write("train: images/train\nval: images/val\ntest: images/test\n")
        fh.write("names:\n")
        for i, c in enumerate(CLASSES):
            fh.write(f"  {i}: {c}\n")
    print("written:", dict(written))
    print("per-class:", {sp: dict(c) for sp, c in per_class.items()})
    with open(os.path.join(out_root, "stats.json"), "w", encoding="utf-8") as fh:
        json.dump({"written": dict(written),
                   "per_class": {sp: dict(c) for sp, c in per_class.items()},
                   "users": {"total": n_u, "val": n_val, "test": n_test},
                   "classes": CLASSES, "commands": COMMANDS}, fh, indent=2)
    print("wrote", yaml_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inspect", "build"])
    ap.add_argument("--out", default="data/hagrid_yolo")
    ap.add_argument("--cap", type=int, default=0, help="max images per class per split, 0=no cap")
    ap.add_argument("--neg_ratio", type=float, default=0.15, help="share of negative images per split")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"inspect": cmd_inspect, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
