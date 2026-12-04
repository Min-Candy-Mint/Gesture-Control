# 使用说明（在你自己的桌面上跑）

本仓库里的 `.venv` 已经装好 torch 2.4.0+cu121、ultralytics、onnxruntime，直接用它跑即可。
所有命令都在仓库根目录 `final\` 下执行。

## 1. 一条命令看效果（无摄像头）

用测试集图片合成的视频验证整条链路（检测 → 状态机 → 提示层），不真正移动鼠标：

```powershell
.venv\Scripts\python.exe tools\make_test_clip.py --out data\demo_clip.mp4
.venv\Scripts\python.exe src\demo_mouse.py --weights runs\detect\yolo11n_640\weights\best.pt `
    --source data\demo_clip.mp4 --dry-run --auto-arm --record reports\figs\demo_dryrun.mp4
```

## 2. 真正的摄像头 demo（会接管鼠标）

先确认本机允许鼠标注入（把光标移到屏幕中心再复原，不做点击）：

```powershell
whoami /groups | findstr /i Mandatory     # 必须是 Medium Mandatory Level
.venv\Scripts\python.exe tools\desktop_check.py
.venv\Scripts\python.exe tools\test_mouse.py
```

- `whoami` 显示 `Untrusted` 或 `Low` 说明这个终端在**沙箱/受限令牌**里，注入会被系统静默丢弃——
  请用自己打开的 PowerShell（`Win+X` → 终端）重开一次，确认显示 `Medium`。
- `desktop_check.py` 打印 session / window station / desktop / integrity：
  正常应为 `session 1 / WinSta0 / Default / Medium(8192)`。
- `test_mouse.py` 会逐个尝试 5 种注入通道（SetCursorPos / SendInput 绝对与相对 / mouse_event 绝对与相对），
  打印哪一个可用。demo 会自动选中可用的那个并打印 `[info] 光标由 xxx 驱动`；
  也可以加 `--transport mouse_event_abs` 之类固定使用（碰到 SendInput 被安全软件拦截、
  但老式 mouse_event 可用的机器时很有用）。

```powershell
.venv\Scripts\python.exe src\demo_mouse.py --weights runs\detect\yolo11n_640\weights\best.pt
```

- 窗口出现后按 **空格** 才接管鼠标（默认不接管，安全）。
- 手势对照：`one` 移动光标、`peace` 单击、`fist` 按住拖拽、`palm` 待机、`like/dislike` 滚动。
- 按 `r` 把光标复位到屏幕中心，按 `q` 或 `ESC` 退出（退出会自动释放按下的左键）。
- 觉得光标太飘：`--cursor-alpha 0.2`；觉得太钝：`--cursor-alpha 0.5`。
- 手要伸很远才到屏幕边缘、或手靠上下边容易被切掉画面：`--gain 2.5`（默认 2.0）。gain 越大，
  手只需在画面中间更小的范围内移动就能扫完整块屏幕，手不容易离开画面。
- 手框一碰到画面边框光标就乱跳：`--edge-margin 0.08`（默认 0.04）。手框进入边缘区域时
  光标会冻结（左上角显示 `EDGE`），不再跟随被切掉一半的手心。
- 左右方向反了：`--mirror`。竖直方向单独调灵敏度：`--gain-y 1.8` / `--gain-x 2.5`。
- 窗口里的灰色细框是**映射区**，大小由 `--gain` 决定（gain 2.0 时约占画面中间一半）。

录演示视频（画面是带检测框的合成视图，配合系统录屏一起用效果更好）：

```powershell
.venv\Scripts\python.exe src\demo_mouse.py --weights runs\detect\yolo11n_640\weights\best.pt `
    --record demo_raw.mp4
```

## 3. 复现训练与评测

```powershell
# 数据（已构建过可跳过；会重新抽 1 GB 数据集）
.venv\Scripts\python.exe src\build_dataset.py build --cap 3000 --neg_ratio 0.15
.venv\Scripts\python.exe tools\check_dataset.py

# 训练（单卡 8G，约 4 分钟/epoch）
.venv\Scripts\python.exe src\train.py --epochs 80 --batch 32 --imgsz 640 `
    --name yolo11n_640 --extra "cache=ram,close_mosaic=15"

# 评测 + 延迟
.venv\Scripts\python.exe src\evaluate.py --weights runs\detect\yolo11n_640\weights\best.pt `
    --split test --bench_imgsz 640,416 --out reports\eval_yolo11n_640.json

# ONNX 导出 + 一致性核对
.venv\Scripts\python.exe src\export_onnx.py --weights runs\detect\yolo11n_640\weights\best.pt
.venv\Scripts\python.exe tools\check_onnx.py
```

## 4. 生成报告

```powershell
# 用 DSH 自带 python（有 python-docx）
& "$env:APPDATA\tokenworks-desktop-harness\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" `
  tools\make_report_docx.py --out "docs\学号+姓名+基于目标检测的手势操控.docx"
```

报告里的数字全部来自 `reports/*.json` 与 `runs/detect/*/results.csv`，重跑训练后重新生成即可。

## 5. 常见问题

**训练报 `PermissionError: [WinError 5]` 或 `_winapi.CreateFile`**
本机沙箱禁止命名管道，`src/ultra_patch.py` 已把 ultralytics 的线程池换成串行实现；如果你在
普通桌面环境跑（没有这个沙箱），可以删掉对 `patch_serial_pool()` 的调用并加 `--workers 4` 提速。

**摄像头打不开**
`--source 1` 换摄像头序号；或者先用手机录一段手势视频，用 `--source xxx.mp4` 跑。

**demo 里鼠标乱动**
先把 `--dry-run` 打开确认识别没错，再逐步把 `--conf` 提高（默认 0.60 已按阈值扫描结果选定；
0.70 会把误触发率从约 20% 压到 12%，代价是召回从 96% 降到 94%）。
