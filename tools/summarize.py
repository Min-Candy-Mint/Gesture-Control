"""Write docs/RESULTS.md: one Markdown table per measured artefact.

usage: python tools/summarize.py
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = "docs/RESULTS.md"
CLASSES = ["one", "peace", "fist", "palm", "like", "dislike"]


def load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def main():
    lines = ["# 实验结果汇总", "",
             "> 本文件由 `tools/summarize.py` 从 `reports/*.json` 自动生成，重跑实验后重新生成即可。", ""]

    ds = load("reports/dataset_stats.json")
    if ds:
        lines += ["## 1 数据集", "", "| 划分 | 图像 | 标注框 | 负样本 |", "|---|---|---|---|"]
        for sp in ("train", "val", "test"):
            s = ds.get("splits", {}).get(sp, {})
            lines.append(f"| {sp} | {s.get('images', '-')} | {s.get('boxes', '-')} | "
                         f"{s.get('negatives', '-')} |")
        lines += ["", f"质量检查问题数：**{ds.get('problem_count', 0)}**", ""]

    evals = sorted(glob.glob("reports/eval_*.json"))
    evals = [e for e in evals if "ep5" not in os.path.basename(e)]
    if evals:
        lines += ["## 2 主结果（test split，主体无关）", "",
                  "| 实验 | imgsz | P | R | mAP50 | mAP50-95 |", "|---|---|---|---|---|---|"]
        rows = []
        for path in evals:
            d = load(path) or {}
            o = d.get("overall", {})
            name = os.path.basename(path)[5:-5]
            rows.append(f"| {name} | {d.get('imgsz', '-')} | {o.get('precision', '-')} | "
                        f"{o.get('recall', '-')} | {o.get('mAP50', '-')} | {o.get('mAP50_95', '-')} |")
        lines += rows + [""]

        best = max(evals, key=lambda p: (load(p) or {}).get("overall", {}).get("mAP50", 0))
        baseline = next((p for p in evals if os.path.basename(p) == "eval_yolo11n_640.json"), best)
        d = load(baseline) or {}
        lines += [f"### 逐类指标：{os.path.basename(baseline)[5:-5]}（基线）", "",
                  "| 类别 | P | R | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
        for c in d.get("per_class", []):
            lines.append(f"| {c['class']} | {c['precision']} | {c['recall']} | "
                         f"{c['mAP50']} | {c['mAP50_95']} |")
        lines.append("")
        lat = d.get("latency") or {}
        if lat:
            lines += ["### 端到端延迟（PyTorch，RTX 4060 Laptop）", "",
                      "| imgsz | 中位/ms | P95/ms | FPS |", "|---|---|---|---|"]
            for size, v in lat.items():
                lines.append(f"| {size} | {v['median_ms']} | {v['p95_ms']} | {v['fps']} |")
            lines.append("")

    onnx = load("reports/onnx_bench.json")
    if onnx:
        b = onnx.get("bench") or {}
        prov = ",".join(str(p).replace("ExecutionProvider", "") for p in b.get("providers", []))
        lines += ["## 3 部署", "",
                  f"- ONNX 模型：`{onnx.get('onnx')}`，{onnx.get('size_mb')} MB",
                  f"- onnxruntime Provider：{prov}",
                  f"- 中位延迟 {b.get('median_ms')} ms / {b.get('fps')} FPS（imgsz {onnx.get('imgsz')}）",
                  ""]

    fps = sorted(p for p in glob.glob("reports/fp_rate_*.json") if "interim" not in p)
    if fps:
        lines += ["## 4 误触发率（固定负样本集，164 张）", "",
                  "| 模型 | conf≥0.25 | conf≥0.45 | conf≥0.60 | 有害@0.60* |", "|---|---|---|---|---|"]
        for path in fps:
            d = load(path) or {}
            cr = d.get("conf_rates", {})
            name = os.path.basename(path)[8:-5]
            brk = load(f"reports/fp_breakdown_{name}.json") or {}
            harmful = "-"
            if brk.get("triggered") or brk.get("by_class") is not None:
                benign = brk.get("by_class", {}).get("palm", 0)
                trig = brk.get("triggered", 0)
                n = d.get("negatives", 0) or 1
                harmful = f"{100.0 * (trig - benign) / n:.1f}%"
            lines.append(f"| {name} | {cr.get('0.25', '-')}% | {cr.get('0.45', '-')}% | "
                         f"{cr.get('0.6', '-')}% | {harmful} |")
        lines += ["", "*“有害”指误判成 one/peace/fist/like/dislike 中任意一类——这些会真正驱动鼠标；"
                      "误判成 palm 对应待机，不产生动作。", ""]

    sweeps = sorted(glob.glob("reports/threshold_sweep_*.json"))
    if sweeps:
        d = load(sweeps[0]) or {}
        lines += [f"## 5 置信度阈值扫描（{os.path.basename(sweeps[0])[16:-5]}）", "",
                  "| conf | P | R | F1 | 误触发率 |", "|---|---|---|---|---|"]
        for r in d.get("rows", []):
            if r["conf"] in (0.3, 0.45, 0.55, 0.6, 0.65, 0.7, 0.8):
                lines.append(f"| {r['conf']:.2f} | {r['precision']} | {r['recall']} | "
                             f"{r['f1']} | {r['mis_trigger_pct']}% |")
        lines.append("")

    lines += ["## 6 复现", "",
              "```powershell",
              ".venv\\Scripts\\python.exe tools\\finalize.py --report",
              ".venv\\Scripts\\python.exe tools\\summarize.py",
              "```", ""]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
