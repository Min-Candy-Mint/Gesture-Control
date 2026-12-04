# 提交清单与说明

> 截止：**12 月 19 日前**发给助教。文档/视频命名：`学号+姓名+选题题目`。仅需电子版。

## 1 要交的东西

| 交付物 | 文件 | 状态 |
|---|---|---|
| 大作业文档（Word/PDF，二选一） | `docs/基于目标检测的手势操控_大作业报告.docx`（同名 `.pdf`） | 已生成，最终版待实验跑完后重出 |
| 演示视频（10s～2min） | `学号+姓名+基于目标检测的手势操控.mp4` | 需你按 `docs/demo_script.md` 录制 |
| 代码 git 链接 | 仓库根目录即项目根（`src/`、`tools/`、`docs/`） | 需你 `git init` 后推到 GitHub/Gitee |

文档里必须出现的四要素（已在报告对应章节写好）：数据集说明、模型结构（图 3）、实验设置（表 4）、
优化过程与结果分析（第 4、5 章）、创新点（第 7 章）。

## 2 交之前 5 分钟自查

```powershell
# 1) 数据集是否完整（应输出 0 问题）
.venv\Scripts\python.exe tools\check_dataset.py

# 2) 指标与图是否齐全（应输出 runs 列表并生成图）
.venv\Scripts\python.exe tools\summarize.py

# 3) 报告能否复现（重新生成 docx）
$PY="$env:APPDATA\tokenworks-desktop-harness\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $PY tools\make_report_docx.py --out "docs\学号+姓名+基于目标检测的手势操控.docx"

# 4) 鼠标注入是否可用（应 move_ok=True）
.venv\Scripts\python.exe tools\test_mouse.py
```

## 3 视频拍摄要点（详见 docs/demo_script.md）

1. 先跑 `--dry-run` 彩排，确认 6 个手势都能稳定识别；
2. 正式录制：`src\demo_mouse.py --record demo_raw.mp4`，同时开系统录屏；
3. 按分镜表剪到 75 秒左右，加中文字幕；
4. 文件名改成 `学号+姓名+基于目标检测的手势操控.mp4`。

## 4 文档里需要你补的两处

- 封面：`姓名：__________ 学号：__________`（报告第 1 页）——生成脚本里是占位符，导出后手动填，
  或在 `tools/make_report_docx.py` 的 `main()` 里改默认值；
- 若你最终换了数据集或加了 IPN Hand 视频做跨域实验，记得同步改第 2.1 节的说法。

## 5 代码来源声明（避免"抄袭"判定）

- 检测框架：Ultralytics YOLO11（`ultralytics` 包），论文与仓库已在参考文献 [3] 标注；
- 数据集：HaGRID（ICCV 2023）30k 384p 子集，CC-BY-SA-4.0，参考文献 [1]；
- 本作业自主实现的部分：数据构建与清洗流水线（`src/build_dataset.py`、`tools/check_dataset.py`）、
  负样本/拒绝类策略、时序稳定层（`GestureFilter`）与控制状态机（`src/demo_mouse.py`）、
  ONNX 导出与延迟基准（`src/export_onnx.py`、`tools/check_onnx.py`）、误触发率与阈值扫描
  （`tools/fp_rate.py`、`tools/threshold_sweep.py`）、全部文档与图表脚本；
- 报告中已注明上述边界，符合"引用他人代码需明确标注来源并说明修改部分"的要求。

## 6 复现环境

`.venv`（Python 3.10 + torch 2.4.0+cu121 + ultralytics 8.4.99 + onnxruntime 1.23.2），
RTX 4060 Laptop 8G，单卡约 3.3 min/epoch（640 输入、10k 训练图）。
若在无沙箱的普通环境运行，可把 `src/train.py` 里的 `patch_serial_pool()` 去掉并设 `--workers 4`。
