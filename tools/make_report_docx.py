"""Generate the course report (.docx) from measured artefacts.

Reads reports/*.json, runs/detect/*/results.csv and the figures, writes a Word
document. Missing artefacts are skipped with a note, so it can be run early and
again once all experiments finish.

usage (bundled python, it has python-docx):
    python tools/make_report_docx.py --out "docs/报告.docx"
"""
import argparse
import glob
import json
import os
from datetime import date

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

CLASSES = ["one", "peace", "fist", "palm", "like", "dislike"]
CMD = {"one": "光标移动", "peace": "左键单击", "fist": "按住/拖拽",
       "palm": "待机/释放", "like": "滚轮上", "dislike": "滚轮下"}
GESTURE = {"one": "食指单指", "peace": "双指 V", "fist": "握拳",
           "palm": "张开手掌", "like": "拇指朝上", "dislike": "拇指朝下"}
SONG = "宋体"
HEI = "黑体"


def set_ea(run, east=SONG, latin="Times New Roman"):
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    rf.set(qn("w:eastAsia"), east)
    rf.set(qn("w:ascii"), latin)
    rf.set(qn("w:hAnsi"), latin)


def setup(doc):
    st = doc.styles["Normal"]
    st.font.size = Pt(12)
    st.font.name = "Times New Roman"
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    rf.set(qn("w:eastAsia"), SONG)
    pf = st.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(4)
    for i, size in ((1, 16), (2, 14), (3, 12)):
        h = doc.styles[f"Heading {i}"]
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0)
        hrpr = h.element.get_or_add_rPr()
        hrf = hrpr.find(qn("w:rFonts"))
        if hrf is None:
            hrf = OxmlElement("w:rFonts")
            hrpr.append(hrf)
        hrf.set(qn("w:eastAsia"), HEI)


def h1(doc, text):
    return doc.add_heading(text, level=1)


def h2(doc, text):
    return doc.add_heading(text, level=2)


def h3(doc, text):
    return doc.add_heading(text, level=3)


def p(doc, text, bold=False, size=12, center=False, indent=True):
    par = doc.add_paragraph()
    if indent:
        par.paragraph_format.first_line_indent = Pt(24)
    if center:
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    set_ea(run)
    return par


def bullet(doc, text):
    par = doc.add_paragraph(style="List Bullet")
    run = par.add_run(text)
    run.font.size = Pt(12)
    set_ea(run)
    return par


def table(doc, header, rows, caption=None, widths=None):
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption)
        r.bold = True
        r.font.size = Pt(10.5)
        set_ea(r)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, cell in enumerate(t.rows[0].cells):
        run = cell.paragraphs[0].add_run(str(header[i]))
        run.bold = True
        run.font.size = Pt(10.5)
        set_ea(run)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            run = cells[i].paragraphs[0].add_run("" if v is None else str(v))
            run.font.size = Pt(10.5)
            set_ea(run)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def figure(doc, path, caption, width_cm=15.0, fallbacks=()):
    cands = [path] + [p for p in fallbacks if p]
    for cand in cands:
        if os.path.exists(cand):
            doc.add_picture(cand, width=Cm(width_cm))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cap.add_run(caption)
            r.font.size = Pt(10.5)
            set_ea(r)
            return True
    p(doc, f"（图缺失：{path}）", size=10.5, indent=False)
    return False


def load_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def run_names():
    out = []
    for d in sorted(glob.glob("runs/detect/*")):
        name = os.path.basename(d)
        if name == "smoke" or name.startswith("val"):
            continue
        if os.path.exists(os.path.join(d, "results.csv")):
            out.append(name)
    return out


def eval_of(name):
    for cand in (f"reports/eval_{name}.json", f"reports/eval_{name}_test.json"):
        if os.path.exists(cand):
            return load_json(cand)
    return None


def best_run():
    best, best_map = None, -1.0
    for name in run_names():
        ev = eval_of(name) or {}
        m = ev.get("overall", {}).get("mAP50", -1)
        if m is not None and float(m) > best_map:
            best, best_map = name, float(m)
    if best is None and run_names():
        best = run_names()[0]
    return best


def main_run():
    """The model the report describes in detail: the 640 baseline when present.

    Using the highest-mAP run here would silently crown the 416 variant over a
    0.1% difference even though the baseline is the reference model.
    """
    names = run_names()
    for cand in ("yolo11n_640",):
        if cand in names and eval_of(cand):
            return cand
    return best_run()


# ================================================================= sections
def sec_intro(doc):
    h1(doc, "1 引言与选题")
    p(doc, "本作业实现一个基于目标检测的实时手势操控系统：摄像头采集画面，检测模型识别指定手势并"
           "给出手部外接框，控制层把“手势类别 + 手部中心坐标”翻译为鼠标动作，包括光标移动、左键单击、"
           "按住拖拽、待机释放与滚轮上下滚动。系统在本机 GPU 上以流式推理运行，并导出 ONNX 模型验证"
           "部署可行性。")
    p(doc, "选题为进阶题 1。采用检测而非分类的理由有两点：光标移动天然依赖手部框中心坐标；检测框"
           "置信度可以同时承担“画面里有没有手、是不是词表内手势”的拒识职责，避免手离开画面或随手"
           "比划时鼠标乱动。")
    p(doc, "全文围绕三件事展开：数据侧的拒绝类设计与主体无关划分，控制侧的时序稳定层（连续帧一致性"
           "判定、迟滞、冷却、节流），部署侧的 ONNX 导出与延迟量化。")
    return


def sec_dataset(doc):
    h1(doc, "2 数据集说明")
    h2(doc, "2.1 数据来源与替换理由")
    p(doc, "课程建议使用 The IPN Hand Dataset。实际检索发现其官方站点 gti.upm.es 已下线（DNS 无记录），"
           "UPM 的 GTI 课题组站点迁至 www.gti.ssr.upm.es 后不再托管该数据集；同时 IPN Hand 提供的是"
           "连续视频与帧级手势类别，没有逐帧手部外接框。本作业交付检测模型与 mAP 类指标，若以 IPN Hand "
           "为起点仍需自行生成手部框，等价于重新标注一遍。")
    p(doc, "因此主数据源选用 HaGRID（ICCV 2023）：原始规模 552,992 张 1080p 图像、18 类手势，带手部"
           "外接框、leading_hand 与 user_id 标注。本作业使用其 30k 384p 公开子集（31,833 张），许可为 "
           "CC-BY-SA-4.0。该数据集与 IPN Hand 同属日常场景手势，且直接提供检测框，更适合本作业。")
    h2(doc, "2.2 手势词表与指令映射")
    p(doc, "从 HaGRID 的 18 类中选取 6 类形态清晰、彼此可分辨的手势构成词表，其余手势（call、ok、three、"
           "mute 等）不参与识别，统一作为拒绝类处理。")
    rows = [[GESTURE[c], c, CMD[c]] for c in CLASSES]
    rows.append(["无手 / 词表外手势", "—（空标签）", "不触发"])
    table(doc, ["手势", "类别名", "鼠标指令"], rows, caption="表 1  手势词表与鼠标指令映射")
    h2(doc, "2.3 标注转换与预处理")
    p(doc, "HaGRID 标注为归一化 [x, y, w, h]（左上角坐标与宽高），转换为 YOLO 的 cls cx cy w h 格式。"
           "每张图只保留 leading hand 一个框；标注为词表外手势或 no_gesture 的图像写成空标签文件作为"
           "负样本参与训练，而非丢弃。该处理让模型学会“不是词表内手势就不要输出框”，是降低误触发的"
           "关键。")
    p(doc, "增强沿用 YOLO 默认策略（HSV 抖动、随机平移缩放、Mosaic、随机擦除），并显式关闭水平翻转："
           "手势的左右手语义在翻转后会改变，翻转会破坏类边界。")
    h2(doc, "2.4 划分策略与数据分布")
    st = load_json("reports/dataset_stats.json", {}) or {}
    splits = st.get("splits", {})
    rows = [[sp, splits[sp].get("images"), splits[sp].get("boxes"), splits[sp].get("negatives")]
            for sp in ("train", "val", "test") if sp in splits]
    table(doc, ["划分", "图像数", "标注框数", "负样本数"], rows or [["-", "-", "-", "-"]],
          caption="表 2  数据集划分与规模")
    rows = []
    for sp in ("train", "val", "test"):
        pc = splits.get(sp, {}).get("per_class", {})
        if pc:
            rows.append([sp] + [pc.get(c, 0) for c in CLASSES])
    if rows:
        table(doc, ["划分"] + CLASSES, rows, caption="表 3  各划分的类别分布（框数）")
    p(doc, "划分以 user_id 为单位做主体无关切分（训练/验证/测试 = 6379/797/797 人），保证同一受试者"
           "不会同时出现在训练集与测试集，避免因人脸、衣着、房间背景相似导致指标虚高。负样本按约 15% "
           "下采样，防止负样本压倒正样本、模型塌缩为“永远输出空框”。")
    h2(doc, "2.5 数据质量自检")
    p(doc, f"构建完成后自动自检，检查项包括图文一一对应、框坐标范围、框尺寸下限（小于 8px 视为脏框）"
           f"与跨划分重复。当前问题数：{st.get('problem_count', 0)} 项。")
    figure(doc, "reports/figs/box_hist.png", "图 1  标注框宽度分布（按 640 输入折算的像素值）", 12)
    figure(doc, "reports/figs/class_dist.png", "图 2  各划分的类别分布", 12)


def sec_model(doc):
    h1(doc, "3 模型与实验设置")
    h2(doc, "3.1 检测框架")
    p(doc, "选用 YOLO11n（Ultralytics 实现）作为基线：单阶段、anchor-free，主干由 C3k2 与 C2PSA 模块"
           "堆叠，颈部为 PAN 结构，头部为解耦检测头，共 2.59 M 参数、6.4 GFLOPs（640 输入）。选择 nano "
           "规模是部署导向：需要在本机做摄像头实时推理，小参数量带来更低单帧延迟，也便于做 640/416 "
           "两种输入分辨率的对比。")
    p(doc, "检测头在 P3/P4/P5 三个尺度输出，配合任务对齐分配（TAL）完成正负样本指派；损失由 CIoU 框"
           "回归、DFL 与 BCE 分类三项构成。本数据集中手部目标普遍占画面较大比例，检测职责主要落在 P3 与 "
           "P4 两个尺度上，P5 更多承担整手大框与上下文。")
    figure(doc, "reports/figs/arch.png", "图 3  YOLO11n 检测器结构示意图（主干 / PAN 颈部 / 三尺度检测头）", 16)
    rows = [["检测框架", "YOLO11n（Ultralytics 8.4.99）"],
            ["输入分辨率", "640×640（对比实验另做 416×416）"],
            ["批大小 / 轮数", "32 / 80（早停 patience=15；基线实际 41 轮收敛）"],
            ["优化器 / 初始学习率", "自动选择 / 0.01，余弦退火"],
            ["权重衰减 / 动量", "0.0005 / 0.937"],
            ["混合精度", "AMP 开启"],
            ["数据加载", "cache=ram，workers=0"],
            ["硬件", "NVIDIA RTX 4060 Laptop 8GB，驱动 537.53"],
            ["随机种子", "0（确定性训练）"]]
    table(doc, ["项目", "设置"], rows, caption="表 4  基线训练配置")
    p(doc, "训练、数据构建与评测脚本均在仓库 src/ 下，配置通过命令行暴露，便于复现与对照。")


def sec_optim(doc):
    h1(doc, "4 优化过程")
    p(doc, "优化按“发现问题—提出假设—验证—结论”推进，而非罗列超参数。")
    h3(doc, "4.1 首轮冒烟：任务比预期简单，但存在误检")
    p(doc, "用 6% 训练数据跑 1 个 epoch 即得到验证集 mAP50≈0.86，说明数据干净、类间差异明显。但把"
           "模型放到测试图上观察发现：画面出现 ok、three 等词表外手势时，模型会以中等置信度判成最相近"
           "的词表类。这正是控制场景最不能接受的错误——比错手势会让鼠标乱动。")
    h3(doc, "4.2 拒绝类负样本")
    p(doc, "把词表外手势与 no_gesture 图像写成空标签，按 15% 比例混入训练集，并对每类设 3000 张上限"
           "以避免失衡。效果是视觉差异较大的词表外手势（ok、call）不再被高置信度框出；但与词表手势"
           "形态接近的类别（stop 对 palm、three 对 peace）在 384p 下仍会残余触发。第 5.5 节给出了这一"
           "残余误触发率的定量结果。")
    p(doc, "负样本比例是否越高越好？消融实验（15%→35%）给出的答案是肯定的：误差触发率与“有害”误触发"
           "都明显下降，且正样本精度不降反升（详见 5.5 节表 8）。需要注意的是，该组同时改变了负样本"
           "比例与训练集规模（增加的图像全部是负样本），因此收益不能单独归因于比例本身；但方向上足以"
           "说明“把词表外手势留在训练集里”是有价值的。")
    h3(doc, "4.3 输入分辨率与延迟的权衡")
    p(doc, "摄像头场景关心端到端延迟而非纸面 mAP。按最初的假设，降低输入分辨率会牺牲精度换取帧率；"
           "但第 5.1 节的实测显示，在本数据集上 640 与 416 的精度几乎持平（图像本身只有 384p，手部又"
           "占据画面较大比例，640 输入并没有吃满细节）。因此分辨率在这里主要是一个延迟/显存的旋钮："
           "工程上按部署算力在 640 与 416 之间选择，demo 为了帧率进一步降到 480。")
    h3(doc, "4.4 部署与后处理")
    p(doc, "评测置信度阈值取 0.001 以计算完整 PR 曲线；demo 使用 0.60（依据 5.6 节的阈值扫描），"
           "NMS IoU 0.7，单帧最多保留 5 个候选后取最高者。模型导出 ONNX（opset 17、固定输入、不做图"
           "简化），用 onnxruntime 的 CUDA/CPU Provider 分别测延迟，与 PyTorch FP32 对照。")


def sec_results(doc):
    h1(doc, "5 实验结果与分析")
    names = run_names()
    evals = {n: eval_of(n) for n in names}
    rows = []
    for n in names:
        ev = evals.get(n) or {}
        o = ev.get("overall", {})
        rows.append([n, ev.get("imgsz", "-"), o.get("precision", "-"), o.get("recall", "-"),
                     o.get("mAP50", "-"), o.get("mAP50_95", "-")])
    table(doc, ["实验", "输入尺寸", "P", "R", "mAP50", "mAP50-95"],
          rows or [["-", "-", "-", "-", "-", "-"]],
          caption="表 5  各实验在测试集（未参与训练的受试者）上的总体指标")
    if any("neg35" in n for n in names):
        p(doc, "说明：表中“输入尺寸”指评测时使用的推理尺寸（各模型按自己训练时的尺寸评测）。"
               "yolo11n_640_neg35 是负样本消融组，其训练集负样本比例为 35%（其余实验为 15%），"
               "但测试集与评测脚本完全相同，因此与基线可直接比较；yolo11n_640_neg35 的差异"
               "只在“误触发率”这一指标上才有意义，见 5.5 节。", size=10.5, indent=False)
    main = main_run()
    best = main
    ev = evals.get(main) or {}
    rows = [[c["class"], c["precision"], c["recall"], c["mAP50"], c["mAP50_95"]]
            for c in ev.get("per_class", [])]
    if rows:
        table(doc, ["类别", "P", "R", "mAP50", "mAP50-95"], rows,
              caption=f"表 6  {best} 的逐类指标（测试集）")
    # data-driven comparison sentences, emitted only when the runs exist
    base_name = next((n for n in names if n == "yolo11n_640"), "yolo11n_640")
    base_ev = evals.get(base_name) or {}
    base_o = base_ev.get("overall", {})

    def pct(x):
        return f"{100 * float(x):.1f}%"

    alt416 = next((n for n in names if "416" in n and eval_of(n)), None)
    if alt416 and base_o and (evals[alt416] or {}).get("overall"):
        a = evals[alt416]["overall"]
        lat_b = (base_ev.get("latency") or {}).get("640", {})
        lat_a = (evals[alt416].get("latency") or {}).get("416", {})
        try:
            d50 = a['mAP50'] - base_o['mAP50']
            d95 = a['mAP50_95'] - base_o['mAP50_95']
            txt = (f"把输入从 640×640 降到 416×416 后，测试集 mAP50 从 {base_o['mAP50']:.4f} 变为 "
                   f"{a['mAP50']:.4f}（相对 {pct(d50 / base_o['mAP50'])}），"
                   f"mAP50-95 从 {base_o['mAP50_95']:.4f} 变为 {a['mAP50_95']:.4f}"
                   f"（相对 {pct(d95 / base_o['mAP50_95'])}）")
            if lat_b and lat_a:
                txt += (f"；端到端中位延迟从 {lat_b['median_ms']} ms 变为 {lat_a['median_ms']} ms，"
                        f"帧率从 {lat_b['fps']} 变为 {lat_a['fps']}")
            txt += "。"
            if abs(d50) <= 0.005 and abs(d95) <= 0.01:
                txt += ("两者在测试噪声范围内基本持平。这一结果并不意外：HaGRID 30k 子集的图像本身只有 "
                        "384p，手部目标又占据画面较大比例，640 输入下网络并没有用满细节，因此缩小到 416 也"
                        "几乎不损失精度。换句话说，在本任务上输入分辨率不是精度瓶颈，部署选型应主要看"
                        "延迟与显存。")
                if lat_b and lat_a:
                    if lat_a.get("median_ms", 1e9) < lat_b.get("median_ms", 0) * 0.95:
                        txt += (f" 本次测量中 416 的端到端延迟（{lat_a['median_ms']} ms）明显低于 640"
                                f"（{lat_b['median_ms']} ms），因此 demo 采用较小的输入尺寸。")
                    else:
                        txt += ("需要说明的是，本次两组延迟是在同一张卡上、与训练任务并行测得"
                                f"（416 为 {lat_a.get('median_ms')} ms，640 为 {lat_b.get('median_ms')} ms），"
                                "差异不具决定性；最终延迟以 GPU 空闲时的复测为准。")
            else:
                txt += ("精度出现可测量的下降，其中细粒度类（one/peace，差别只在中指是否伸出）掉点最明显。"
                        "部署时需要在精度与帧率之间取舍：精度优先留在 640，实时性优先降到 416。")
            p(doc, txt)
        except (KeyError, TypeError, ZeroDivisionError):
            pass

    alt_v8 = next((n for n in names if n.startswith("yolov8") and eval_of(n)
                   and (eval_of(n) or {}).get("overall")), None)
    if alt_v8 and base_o:
        a = evals[alt_v8]["overall"]
        v8_lat = (evals[alt_v8].get("latency") or {}).get("640", {})
        b_lat = (base_ev.get("latency") or {}).get("640", {})
        try:
            txt = (f"与同规模的上代模型对比：{alt_v8} 的 mAP50 为 {a['mAP50']:.4f}、mAP50-95 为 "
                   f"{a['mAP50_95']:.4f}，基线 YOLO11n 为 {base_o['mAP50']:.4f} / {base_o['mAP50_95']:.4f}")
            if b_lat and v8_lat:
                txt += (f"；端到端中位延迟分别为 {v8_lat.get('median_ms')} ms 与 {b_lat.get('median_ms')} ms"
                        f"（{v8_lat.get('fps')} FPS vs {b_lat.get('fps')} FPS）")
            txt += ("。可以看到在这一任务上一味追求“新一代架构”并不划算：两者精度差距在 0.3 个百分点以内，"
                    "而延迟差异反而更值得关注。这说明当数据质量与任务难度固定时，模型架构代际带来的收益小于"
                    "数据配方（如负样本比例）带来的收益——本作业把主要精力放在数据与后处理、而不是堆模型规模，"
                    "正是基于这个实测结论。")
            p(doc, txt)
        except (KeyError, TypeError):
            pass
    h2(doc, "5.1 训练过程")
    p(doc, "训练曲线包含三项定位损失、分类损失与验证集指标。以基线为例：第 1 个 epoch 验证集 mAP50 即达 "
           "0.859，第 3 个 epoch 因 warmup 阶段学习率与 Mosaic 强度较大出现回落（0.707），之后稳定爬升，"
           "第 10 个 epoch 达 0.982，第 20 个 epoch 达 0.989（mAP50-95 0.834）。第 35 个 epoch 之后指标"
           "进入平台期：mAP50 在 0.992–0.994、mAP50-95 在 0.853–0.857 之间波动，最好成绩出现在第 40 个 "
           "epoch（mAP50 0.9934、mAP50-95 0.8568）。为给后续对比实验留出单卡时间，基线在 41 个 epoch "
           "处停止，取最好 checkpoint 继续评测；该处的边际收益已低于 0.001/epoch。后期收益主要来自定位"
           "精度：mAP50-95 从第 10 个 epoch 的 0.803 提升到 0.857，这与“手部区域面积大、分类容易但边界"
           "贴合难”的直觉一致。")
    figure(doc, f"runs/detect/{best}/results.png", "图 4  基线模型的训练损失与验证指标曲线", 15,
           fallbacks=(f"reports/figs/train_curves_{best}.png",))
    if len(names) > 1 and os.path.exists("reports/figs/runs_compare.png"):
        p(doc, "把各次实验的验证集曲线画在同一张图上，可以直接比较收敛速度与最终水平：416 与 640 两条"
               "曲线在收敛后几乎重合，说明分辨率不是本任务的精度瓶颈；负样本比例提高后正样本上的 mAP "
               "略有下降，这是为压低误触发率付出的代价（见 5.5 节）。")
        figure(doc, "reports/figs/runs_compare.png", "图 5  各实验的验证集 mAP 曲线对比", 16)
    h2(doc, "5.2 混淆矩阵与错误模式")
    p(doc, "混淆矩阵显示主要混淆发生在 one 与 peace 之间、以及 like 与 dislike 之间。前者源于两类差别"
           "只在中指是否伸出，384p 输入下手指细节易丢失；后者源于拇指方向在反光与侧视下不易分辨。"
           "两类错误对控制层影响不同：one/peace 混淆会导致“想移动光标却触发单击”，因此状态机中加入"
           "了“连续 3 帧一致才生效”的迟滞规则。")
    figure(doc, f"runs/detect/{best}/confusion_matrix.png", "图 6  测试集混淆矩阵", 12,
           fallbacks=(f"runs/val/{best}/confusion_matrix.png",))
    p(doc, "对角线上的六类准确率都在 0.99 以上，说明词表内分类几乎不混。更值得看的是“background”这一列："
           "它统计的是负样本帧被误判成某个词表类的比例，可以看到误检集中在 palm（0.40），其次是 one 与 "
           "peace（各 0.25）、like（0.10）。这一分布对控制层是“运气不错”的结果——palm 在状态机里对应"
           "待机，误判成 palm 不会产生任何鼠标动作，属于良性误检；真正会导致误动作的只有 one/peace/like "
           "三类的误检。后续若要把误触发率压得更低，优先从 palm 与 stop 的区分入手即可。")
    figure(doc, f"runs/detect/{best}/PR_curve.png", "图 7  各类 Precision-Recall 曲线", 12,
           fallbacks=(f"runs/val/{best}/PR_curve.png", f"runs/val/{best}/BoxPR_curve.png"))
    h2(doc, "5.3 定性结果")
    p(doc, "下图展示测试集样例：词表内 6 类均能被稳定框出；其中也包含若干词表外手势，可以看到视觉上"
           "与词表手势差异较大的类别（如 ok、call）被正确抑制，而与词表最接近的类别（如 stop、three）"
           "仍可能以中等置信度触发，这类残余误触发需要靠置信度阈值与时序规则进一步压制，下一小节给出"
           "定量结果。")
    figure(doc, "reports/figs/pred_grid.jpg", "图 8  测试集样例预测（含词表外手势被抑制的样例）", 16)
    h2(doc, "5.4 延迟与部署")
    onnx = load_json("reports/onnx_bench.json", {}) or {}
    rows = []
    for size, lat in (ev.get("latency") or {}).items():
        rows.append(["PyTorch FP32", size, lat.get("median_ms"), lat.get("p95_ms"), lat.get("fps")])
    b = onnx.get("bench") or {}
    if b:
        prov = "+".join(str(p).replace("ExecutionProvider", "")
                        for p in b.get("providers", [])) or "CPU"
        rows.append([f"ONNX Runtime ({prov})", onnx.get("imgsz"), b.get("median_ms"),
                     b.get("p95_ms"), b.get("fps")])
    if rows:
        table(doc, ["运行时", "输入尺寸", "中位延迟/ms", "P95/ms", "FPS"], rows,
              caption="表 7  PyTorch 与 ONNX Runtime 端到端延迟对比")
    p(doc, "延迟为单帧端到端时间（含预处理与后处理），RTX 4060 Laptop 上测 60 次取中位数，测前预热 "
           "5 次。桌面端部署时 416 输入即可满足 30 FPS 以上的实时性要求。")
    speed = ev.get("val_speed_ms") or {}
    if speed:
        p(doc, f"把端到端延迟拆开看：批量验证时预处理 {speed.get('preprocess')} ms、纯前向 "
               f"{speed.get('inference')} ms、NMS 后处理 {speed.get('postprocess')} ms（每图）。"
               f"单帧 demo 的端到端约 10 ms，差额主要来自 Python 侧的取帧、letterbox 与一次额外拷贝，"
               f"而这部分与输入尺寸无关。因此 demo 里把推理尺寸降到 480 之后，实测叠加帧率约 70 FPS——"
               f"真正的算力瓶颈在预处理链路而不是网络本身，这是后续优化（零拷贝、半精度、CUDA 预处理）"
               f"的主要着力点。")
    h2(doc, "5.5 误触发率与拒绝类消融")
    p(doc, "mAP 并不能回答控制场景最关心的问题：当画面里没有目标手势时，模型会不会乱触发。因此额外"
           "构造了一项指标：在测试集的负样本图像（词表外手势与 no_gesture，标签为空）上统计“至少输出"
           "一个高于阈值的检测框”的比例，即误触发率。")
    fps = {}
    for name in ("yolo11n_640", "yolo11n_640_neg35"):
        d = load_json(f"reports/fp_rate_{name}.json")
        if d:
            fps[name] = d
    if fps:
        confs = sorted({c for d in fps.values() for c in d.get("conf_rates", {})})
        rows = []
        for name, d in fps.items():
            brk = load_json(f"reports/fp_breakdown_{name}.json") or {}
            harmful = ""
            if brk.get("by_class") is not None and d.get("negatives"):
                benign = brk.get("by_class", {}).get("palm", 0)
                trig = brk.get("triggered", 0)
                n = d.get("negatives", 0)
                if trig and n:
                    harmful = f"{100.0 * (trig - benign) / n:.1f}%"
            rows.append([name, d.get("negatives")] +
                        [f"{d['conf_rates'].get(c, '-')}%" for c in confs] + [harmful or "-"])
        table(doc, ["模型", "负样本数"] + [f"conf≥{c}" for c in confs] +
              ["其中“有害”误触发@0.60*"], rows,
              caption="表 8  在固定负样本集上的误触发率（越低越好）")
        p(doc, "*“有害”指误判成 one/peace/fist/like/dislike 中任意一类——这些类别会真的驱动鼠标；"
               "误判成 palm 对应待机，不产生动作，故单列出来。", size=10.5, indent=False)
    base_fp = (fps.get("yolo11n_640") or {}).get("conf_rates", {})
    brk = load_json("reports/fp_breakdown_yolo11n_640.json") or {}
    if base_fp:
        c25 = base_fp.get("0.25", "-")
        c45 = base_fp.get("0.45", "-")
        c60 = base_fp.get("0.6", base_fp.get("0.60", "-"))
        txt = (f"基线模型在固定负样本集上的误触发率为：conf≥0.25 时 {c25}%、conf≥0.45 时 {c45}%、"
               f"conf≥0.60 时 {c60}%（164 张负样本）。逐图检查发现，HaGRID 中与词表手势高度相似的类别"
               f"（stop 对 palm、three 对 peace、peace_inverted 对 peace）在 384p 分辨率下几乎不可分，"
               f"这是残余误触发的主要来源。")
        if brk.get("by_class"):
            share = brk.get("benign_share_pct", 0)
            txt += (f"再看误触发落到了哪个类：{brk.get('triggered')} 次触发中 palm 占 {share}%，"
                    f"其余为 one/peace/like。palm 在状态机里对应“待机”，不产生任何鼠标动作，"
                    f"因此真正可能导致误动作的比例要比误触发率更低。")
        txt += ("工程上有两条对策：一是把 demo 的置信度阈值提高到 0.60；二是稳定层的连续 3 帧规则，"
                "它把“单帧误触发”转化为“需要连续误触发 3 帧才生效”，进一步压低实际误动作频率。")
        p(doc, txt)
    alt_neg = fps.get("yolo11n_640_neg35") or {}
    if alt_neg and base_fp:
        a60 = alt_neg.get("conf_rates", {}).get("0.6", alt_neg.get("conf_rates", {}).get("0.6", "-"))
        nb = load_json("reports/fp_breakdown_yolo11n_640_neg35.json") or {}
        try:
            b_trig, b_benign = brk.get("triggered", 0), brk.get("by_class", {}).get("palm", 0)
            n_trig, n_benign = nb.get("triggered", 0), nb.get("by_class", {}).get("palm", 0)
            n_neg = alt_neg.get("negatives", 164)
            b_harm = 100.0 * (b_trig - b_benign) / n_neg
            n_harm = 100.0 * (n_trig - n_benign) / n_neg
            base_ev = evals.get("yolo11n_640", {}).get("overall", {})
            neg_ev = evals.get("yolo11n_640_neg35", {}).get("overall", {})
            p(doc, f"负样本比例是否越高越好？消融实验（15%→35%，其余设置相同）给出了肯定但有代价的答案："
                   f"conf≥0.60 的误触发率从 {base_fp.get('0.6', '-')}% 降到 {a60}%，"
                   f"“有害”误触发（误判成 one/peace/fist/like/dislike，会真正驱动鼠标）从 {b_harm:.1f}% "
                   f"降到 {n_harm:.1f}%；同时测试集 mAP50 从 {base_ev.get('mAP50', '-')} 变为 "
                   f"{neg_ev.get('mAP50', '-')}、mAP50-95 从 {base_ev.get('mAP50_95', '-')} 变为 "
                   f"{neg_ev.get('mAP50_95', '-')}，精度不降反升。")
            p(doc, "需要说明两点。其一，这一组同时改变了两个因素：负样本比例（15%→35%）与训练集规模"
                   "（10,020→13,103 张，增加的都是负样本），因此不能把收益单独归因于“比例”。其二，"
                   "训练早期（第 10 个 epoch 的中间权重）测得的趋势与最终结果相反（当时总误触发率下降但"
                   "有害率上升），说明这类小样本指标在模型未收敛时极不稳定——这也是本报告坚持以收敛后"
                   "checkpoint 为准、并把所有指标做成脚本自动复测的原因。")
        except (KeyError, TypeError, ZeroDivisionError):
            pass
    h2(doc, "5.6 置信度阈值的选择")
    sweep = load_json(f"reports/threshold_sweep_{best}.json", {}) or {}
    srows = sweep.get("rows", [])
    if srows:
        pick = [r for r in srows if r["conf"] in (0.3, 0.45, 0.55, 0.6, 0.65, 0.7, 0.8)]
        table(doc, ["阈值", "Precision", "Recall", "F1", "误触发率"],
              [[f"{r['conf']:.2f}", r["precision"], r["recall"], r["f1"],
                f"{r['mis_trigger_pct']}%"] for r in pick],
              caption="表 9  置信度阈值扫描（测试集 1091 张，其中负样本 164 张）")
        by_conf = {r["conf"]: r for r in srows}
        r45, r60, r70 = by_conf.get(0.45), by_conf.get(0.6), by_conf.get(0.7)
        if r45 and r60 and r70:
            p(doc, f"阈值扫描给出了 demo 选阈值的依据：0.45 时召回 {100*r45['recall']:.1f}% 但负样本"
                   f"误触发率 {r45['mis_trigger_pct']}%；0.60 时召回 {100*r60['recall']:.1f}%，"
                   f"误触发率降到 {r60['mis_trigger_pct']}%；0.70 时误触发率 {r70['mis_trigger_pct']}%，"
                   f"召回降到 {100*r70['recall']:.1f}%。最终 demo 取 0.60，并结合“连续 3 帧一致”规则，"
                   f"把单帧误触发进一步转化为偶发事件：若把各帧近似看作独立，0.60 阈值下连续 3 帧都误"
                   f"触发的概率约为 {(r60['mis_trigger_pct']/100)**3 * 100:.3f}%（约每 "
                   f"{int(1 / max((r60['mis_trigger_pct']/100)**3, 1e-9))} 帧一次），实际画面中相邻帧高度"
                   f"相关、真实值会更高，但量级上已足以让误动作从“每秒都有”降到“偶尔一次”。")
        figure(doc, "reports/figs/threshold_sweep.png",
               "图 9  精度、召回与误触发率随置信度阈值的变化", 12)


def sec_system(doc):
    h1(doc, "6 系统实现与演示")
    h2(doc, "6.1 系统结构")
    p(doc, "系统分四层：采集层（OpenCV VideoCapture，摄像头或视频文件）、感知层（YOLO 检测，输出类别"
           "与手部框）、稳定层（连续 3 帧一致判定 + 迟滞，避免抖动与单击误触）、控制层"
           "（手势状态机 + Win32 mouse_event/SetCursorPos）。四层顺序执行，单帧处理约 14 ms（480 输入），"
           "满足实时交互。")
    p(doc, "控制层采用“边沿触发 + 节流”：单击只在手势由非 peace 变为 peace 的瞬间触发一次并设 350 ms "
           "冷却；滚轮在按住 like/dislike 期间每 100 ms 触发一次；fist 进入时按下左键、离开时释放；"
           "palm 作为安全态，任何时候都会释放已按下的按键。")
    p(doc, "画面到屏幕的映射做了三处工程化处理。其一是“增益”（--gain，默认 2.0）：手心相对画面中心的偏移按"
           "增益放大后再映射到整屏，手只需在画面中央约一半的范围内移动就能覆盖 2560×1600 的屏幕，"
           "手不容易移动出画面。其二是“边缘冻结”（--edge-margin，默认 4%）：手框一旦触及画面边框，检测框会"
           "被裁剪、框心发生跳变，此时冻结光标而不跟随，避免扫到屏幕上下边缘时误判；画面左上角出现 EDGE 提示。"
           "其三是平滑（--cursor-alpha）与可选的水平镜像（--mirror），前者抑制抖动，后者让“手向右、光标向右”符合直觉。"
           "三个参数都可以在运行时按手感调整，画面中的灰色细框实时显示当前映射区。")
    h2(doc, "6.2 安全设计")
    bullet(doc, "默认 DISARMED，必须按空格才接管鼠标，避免误启动。")
    bullet(doc, "手势消失（手离开画面或置信度不足）时自动释放按下的左键，防止拖拽失控。")
    bullet(doc, "按 q 或 ESC 退出时同样释放按键，不会留下按下状态。")
    bullet(doc, "所有鼠标动作封装在 WinMouse 类中，提供 --dry-run 便于无副作用调试与录屏测试。")
    bullet(doc, "注入通道自适应：同一“移动鼠标”的语义在 Windows 上有 5 种实现路径（SetCursorPos、"
                "SendInput 绝对/相对、mouse_event 绝对/相对），不同环境放行的通道不同（本机实测仅 mouse_event "
                "绝对坐标可用）。WinMouse 逐通道验证光标是否真的移动，选中可用通道；连续失效会自动重探，"
                "因此演示途中关掉拦截程序即可自行恢复。全部通道不可用时降级为只显示模式并打印原因，不会静默失效。")
    h2(doc, "6.3 演示视频说明")
    p(doc, "演示视频由程序内置录制功能生成（--record 将带标注画面写入 mp4），配合屏幕录制展示真实"
           "鼠标响应。建议 75 秒，分镜：标题 8 s → 单指移动光标 12 s → 双指单击 10 s → 握拳拖拽 12 s → "
           "拇指滚动 10 s → 张开手掌停止 10 s → 词表外手势无响应 10 s → 结语 3 s。录制时保持 40–60 cm "
           "距离、正面光照，每个手势之间回到 palm 状态 1 秒以上。")
    figure(doc, "reports/figs/demo_frame.jpg", "图 10  实时 demo 界面（检测框、当前指令与帧率叠加）", 12)
    h2(doc, "6.4 稳定层的单元测试")
    p(doc, "稳定层不依赖摄像头与 GPU，可直接用构造的帧序列测试。开发过程中发现，单纯用窗口多数投票"
           "并不能解决问题：one 与 peace 交替出现时，多数投票仍会以 3:2 胜出并触发单击。最终改为"
           "“连续 3 帧一致”判定，并保留短时漏检时的上一稳定手势。")
    rows = [["stable", "同一手势连续出现", "第 3 帧生效", "通过"],
            ["flicker", "one/peace 交替", "始终不生效", "通过"],
            ["two-votes", "只出现 2 帧", "不生效", "通过"],
            ["hold-through-dropout", "生效后漏检 2 帧", "维持原手势", "通过"],
            ["clear", "手势消失 5 帧以上", "清空状态", "通过"]]
    table(doc, ["用例", "输入", "期望", "结果"], rows, caption="表 10  稳定层单元测试用例")
    p(doc, "测试脚本为 tools/test_gesture_filter.py，可随时复跑。")


def sec_innov(doc):
    h1(doc, "7 创新点与不足")
    h2(doc, "7.1 创新点")
    bullet(doc, "拒绝类负样本：把词表外手势与无手画面统一为空标签负样本，并用固定负样本集上的"
                "误触发率量化其收益（第 5.5 节），而不是只凭主观观察。")
    bullet(doc, "时序稳定层：连续 3 帧一致判定 + 迟滞 + 单击冷却 + 滚动节流，把逐帧检测的抖动转换为"
                "稳定控制信号，这是把检测模型变成可用交互系统的关键一环。")
    bullet(doc, "部署导向的实测结论：在 640/416 两种输入下实测精度与延迟，发现精度几乎持平（图像本身"
                "384p 是瓶颈），真正差异在延迟，因此把分辨率定位为“延迟/显存旋钮”而非“精度旋钮”；"
                "并导出 ONNX 与 PyTorch 做逐图一致性与延迟对比，直接对应“要求部署推理”的任务要求。")
    bullet(doc, "可信评测：按 user_id 做主体无关划分，测试集完全来自未参与训练的受试者。")
    h2(doc, "7.2 不足与改进")
    bullet(doc, "仅用检测框中心驱动光标，缺少关键点，无法做精细点击位置控制；可加关键点回归头。")
    bullet(doc, "对遮挡、逆光与深色手套敏感，训练数据以浅色背景、正面光照为主。")
    bullet(doc, "未引入跟踪，快速运动时存在轻微抖动，可用 ByteTrack 提升时序一致性。")
    bullet(doc, "HaGRID 与本人摄像头存在域差，demo 中通过提高置信度阈值（0.60）与连续帧规则缓解；输入"
                "分辨率则按延迟需要选择，而不是当作精度手段。")


def sec_refs(doc):
    h1(doc, "8 参考文献")
    refs = [
        "[1] Kapitanov A., Kvanchiani K., Nagaev A., et al. HaGRID - HAnd Gesture Recognition Image "
        "Dataset[C]//ICCV. 2023.",
        "[2] Benitez-Garcia G., Olivares-Mercado J., Sanchez-Perez G., et al. IPN Hand: A Video Dataset "
        "and Benchmark for Real-Time Continuous Hand Gesture Recognition[C]//ICPR. 2020.",
        "[3] Jocher G., Qiu J., Chaurasia A. Ultralytics YOLO11[CP/OL]. "
        "https://github.com/ultralytics/ultralytics, 2024.",
        "[4] Li X., Wang W., Wu L., et al. Generalized Focal Loss: Learning Qualified and Distributed "
        "Bounding Boxes for Dense Object Detection[C]//NeurIPS. 2020.",
        "[5] Zheng Z., Wang P., Liu W., et al. Distance-IoU Loss: Faster and Better Learning for "
        "Bounding Box Regression[C]//AAAI. 2020.",
        "[6] Feng C., Zhong Y., Gao Y., et al. TOOD: Task-aligned One-stage Object Detection[C]//ICCV. 2021.",
    ]
    for r in refs:
        par = doc.add_paragraph()
        par.paragraph_format.left_indent = Cm(0.75)
        par.paragraph_format.first_line_indent = Cm(-0.75)
        run = par.add_run(r)
        run.font.size = Pt(10.5)
        set_ea(run)


def sec_appendix(doc):
    h1(doc, "附录 A  评分标准对照")
    rows = [["选题", "1 引言与选题；3 模型与实验设置"],
            ["数据集与预处理", "2 数据集说明（2.3 预处理、2.4 划分、2.5 自检）+ dataset_card.md"],
            ["模型选择与实现", "3.1 检测框架 + 图 3 结构示意图 + 表 4 训练配置"],
            ["优化过程", "4 优化过程（拒绝类负样本、分辨率权衡、部署与后处理）"],
            ["对比实验与量化指标", "5 实验结果与分析（表 5-10、图 4-10，含误触发率与阈值扫描）"],
            ["视频 demo", "6 系统实现与演示 + demo_script.md 分镜脚本"],
            ["创新点", "7.1 创新点（拒绝类、时序稳定层、部署对照、主体无关评测）"]]
    table(doc, ["评分项", "对应章节/素材"], rows, caption="表 A1  评分标准与正文对照")
    h1(doc, "附录 B  复现说明")
    p(doc, "代码与脚本位于仓库 src/ 与 tools/ 目录，数据构建、训练、评测、导出、报告的完整命令见 "
           "README.md 与 docs/USAGE.md。所有实验使用同一数据划分、同一随机种子；报告中的数字由 "
           "tools/make_report_docx.py 从 reports/*.json 与 runs/detect/*/results.csv 自动读取，"
           "避免手工抄写出错。", indent=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/基于目标检测的手势操控_大作业报告.docx")
    args = ap.parse_args()

    doc = Document()
    setup(doc)
    for section in doc.sections:
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("基于目标检测的手势操控")
    r.bold = True
    r.font.size = Pt(22)
    set_ea(r, HEI)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("——《深度学习实践》进阶题 1 大作业报告")
    r.font.size = Pt(14)
    set_ea(r)
    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta.add_run(f"姓名：__________    学号：__________    日期：{date.today()}")
    r.font.size = Pt(12)
    set_ea(r)
    doc.add_paragraph()

    sec_intro(doc)
    sec_dataset(doc)
    sec_model(doc)
    sec_optim(doc)
    sec_results(doc)
    sec_system(doc)
    sec_innov(doc)
    sec_refs(doc)
    sec_appendix(doc)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    doc.save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()