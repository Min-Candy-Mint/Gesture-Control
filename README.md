# 手势操控（Gesture Mouse）

用目标检测模型实时识别手势并驱动鼠标：`one` 移动光标、`peace` 左键单击、`fist` 按住拖拽、
`palm` 待机、`like/dislike` 滚轮上下。

## 交付物一览

| 内容 | 位置 |
|---|---|
| 数据集构建（下载→清洗→标注转换→主体无关划分） | `src/build_dataset.py`、`tools/check_dataset.py` |
| 数据集说明卡（来源/许可/预处理/划分/偏差） | [docs/dataset_card.md](docs/dataset_card.md) |
| 训练 | `src/train.py`、`tools/run_queue.py` |
| 评测与量化指标 | `src/evaluate.py`、`tools/threshold_sweep.py`、`tools/fp_rate.py` |
| 部署（ONNX 导出 + 延迟基准 + 一致性核对） | `src/export_onnx.py`、`tools/check_onnx.py` |
| 实时 demo（手势→鼠标） | `src/demo_mouse.py`、[docs/USAGE.md](docs/USAGE.md) |
| 稳定层单元测试 | `tools/test_gesture_filter.py` |
| 可视化图 | `src/predict_samples.py`、`tools/plot_arch.py`、`tools/plot_runs.py` |
| 结果汇总 | [docs/RESULTS.md](docs/RESULTS.md) |
| 无人值守流水线| `tools/night_pipeline.py`、`tools/finalize.py` |

## 数据

原始数据：**HaGRID 30k 384p**（`cj-mills/hagrid-sample-30k-384p`，CC-BY-SA-4.0，31,833 张图，
含手部 bbox 标注与 user_id）。HaGRID 原始全量 552,992 张 1080p、716 GB，本项目取 30k 子集。

> 课程给的 IPN Hand 官方站点 `gti.upm.es/~ipnhand` 已下线（DNS 无记录），且 IPN Hand 只提供
> 视频级手势类别标注、没有逐帧手部框；本作业的判定目标是 bbox 检测，因此选择带手部框标注的
> HaGRID 作为主数据源（课程明确允许"不局限于只用这个数据集"）。理由与对比见 `docs/plan.md`。

构建结果（`--cap 3000 --neg_ratio 0.15`）：

| split | images | boxes | backgrounds |
|---|---|---|---|
| train | 10,020 | 8,517 | 1,503 |
| val | 1,320 | 1,122 | 198 |
| test | 1,091 | 927 | 164 |

6 类均衡（每类 1,381–1,453 个框）；词表外手势（call/ok/three/…）与 no_gesture 作为**空标签负样本**
（拒绝类），占比 15%。划分按 `user_id` 主体无关（train/val/test = 6379/797/797 人），避免同人泄漏。

## 环境

本项目在 Windows + RTX 4060 Laptop 8G 上开发，使用仓库内 `.venv`（Python 3.10，
torch 2.4.0+cu121，ultralytics 8.4.99，onnxruntime 1.23.2）。

```powershell
.venv\Scripts\python.exe src\build_dataset.py build --cap 3000 --neg_ratio 0.15
.venv\Scripts\python.exe tools\check_dataset.py
.venv\Scripts\python.exe src\train.py --epochs 80 --batch 32 --imgsz 640 --name yolo11n_640 --extra "cache=ram,close_mosaic=15"
.venv\Scripts\python.exe src\evaluate.py --weights runs\detect\yolo11n_640\weights\best.pt --split test
.venv\Scripts\python.exe src\export_onnx.py --weights runs\detect\yolo11n_640\weights\best.pt
.venv\Scripts\python.exe src\demo_mouse.py --weights runs\detect\yolo11n_640\weights\best.pt --record demo.mp4
```


## 结果

全部数字见 [docs/RESULTS.md](docs/RESULTS.md)（由 `tools/summarize.py` 从 `reports/*.json` 生成）。
四个实验都在同一测试集（797 名未参与训练的受试者）上评测：

| 实验 | 输入 | mAP50 | mAP50-95 | 端到端延迟 | 误触发率@0.60 |
|---|---|---|---|---|---|
| yolo11n_640（基线） | 640 | 0.9926 | 0.8561 | 10.61 ms / 95 FPS | 7.32% |
| yolo11n_416 | 416 | 0.9934 | 0.8514 | 9.11 ms / 110 FPS | 7.32% |
| yolo11n_640_neg35（负样本 35%） | 640 | 0.9947 | 0.8671 | 10.69 ms / 94 FPS | **1.83%** |
| yolov8n_640（上代架构） | 640 | 0.9948 | 0.8652 | **7.97 ms / 126 FPS** | 4.88% |

三条实测结论：**① 负样本比例是压低误触发最有效的手段**（7.32%→1.83%，精度还略升）；
**② 输入分辨率在本任务上不是精度瓶颈**（640 与 416 相差 0.5 个百分点以内）；
**③ 架构代际差异同样有限**（YOLOv8n 与 YOLO11n 差 0.3 个百分点内，但延迟更低）。
