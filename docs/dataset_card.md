# 数据集说明卡（Dataset Card）

> 对应作业要求的“数据集说明文档（来源、预处理方式、划分策略等）”。

## 1 基本信息

| 项目 | 内容 |
|---|---|
| 数据集名称 | HaGRID Sample 30k 384p（HaGRID 官方 552k 版本的 384p 抽样） |
| 上游数据集 | HaGRID — HAnd Gesture Recognition Image Dataset，ICCV 2023 |
| 获取地址 | `https://hf-mirror.com/datasets/cj-mills/hagrid-sample-30k-384p`（Hugging Face 镜像） |
| 许可 | CC-BY-SA-4.0（署名—相同方式共享），作业中需注明来源与作者 |
| 规模 | 31,833 张图像，每张 1 个手部外接框 + 1 个手势类别 |
| 分辨率 | 长边缩放至 384p（原版为 1080p） |
| 标注字段 | `bboxes`（归一化 xywh）、`labels`、`leading_hand`、`user_id` |
| 采集条件 | 众包志愿者自拍，室内/室外混合，光照、肤色、年龄、背景多样 |

**为什么没用课程建议的 IPN Hand**：其官方站点 `gti.upm.es/~ipnhand` 已下线（DNS 无记录），且
IPN Hand 只有视频级手势类别、没有逐帧手部框，而本作业交付的是 bbox 检测模型与 mAP 指标。
详见 [plan.md](plan.md) 第 0 节。

## 2 类别体系

上游 18 类手势 → 本项目 6 类词表 + 1 个“拒绝类”。

| 本项目类别 | 上游标签 | 鼠标指令 |
|---|---|---|
| one | one | 光标移动 |
| peace | peace | 左键单击 |
| fist | fist | 按住 / 拖拽 |
| palm | palm | 待机 / 释放 |
| like | like | 滚轮上 |
| dislike | dislike | 滚轮下 |
| （负样本，空标签） | call、ok、three、three2、four、mute、rock、stop、stop_inverted、peace_inverted、two_up、two_up_inverted、no_gesture | 不触发 |

映射原则：
1. **只保留形态可分辨且对控制有意义的类**，避免词表过大导致混淆；
2. **词表外手势不丢弃**，而是写成空标签作为负样本，让模型学会“不是词表内手势就不输出框”；
3. 对形态高度相似的类别（stop↔palm、three↔peace），有意让它们留在负样本里，作为难负样本
   训练模型的拒识能力——这也解释了残余误触发率（见报告 5.5 节）。

## 3 预处理流程

1. **解包与索引**：解压 `hagrid-sample-30k-384p.zip`，以 `__index_level_0__` 为图像 ID 关联
   parquet 标注与 jpg 文件；31,833 行标注全部匹配成功。
2. **框格式转换**：HaGRID 的归一化 `[x, y, w, h]`（左上角 + 宽高）→ YOLO 的
   `cls cx cy w h`（中心 + 宽高），`cx = x + w/2`，`cy = y + h/2`。
3. **只手规则**：每张图只保留 leading hand 一个框；图像中出现两只手时按上游 `leading_hand`
   取主导手。
4. **负样本构造**：词表外手势与 `no_gesture` 写成**空 txt 文件**（不是删除图片），并按比例
   下采样（默认 15%，消融实验用 35%），避免负样本压倒正样本。
5. **训练期增强**：HSV 抖动、随机平移缩放、Mosaic、随机擦除（YOLO 默认）；
   **显式关闭水平翻转**——手势的左右手语义与拇指方向在翻转后改变，会破坏类边界。
6. **输入处理**：训练与评测统一 letterbox 到 640×640（消融另做 416×416），保持长宽比。

## 4 划分策略

- **按 `user_id` 做主体无关划分**：7,973 名受试者 → 训练 6,379 / 验证 797 / 测试 797。
- 同一受试者的所有图像只会出现在一个划分中，避免人脸、衣着、房间背景带来的信息泄漏。
- 每类上限 3,000 张（本数据未触发上限），保证类别均衡。
- 负样本按 split 内比例下采样，保证三个划分的负样本占比一致（15%）。

最终规模（默认配置）：

| 划分 | 图像数 | 标注框数 | 负样本数 |
|---|---|---|---|
| train | 10,020 | 8,517 | 1,503 |
| val | 1,320 | 1,122 | 198 |
| test | 1,091 | 927 | 164 |

每类框数：one 1,778 / peace 1,769 / fist 1,734 / palm 1,770 / like 1,732 / dislike 1,783（合计 10,566）。

## 5 质量检查

`tools/check_dataset.py` 自动执行，当前结果 **0 问题**：

- 图片与标签文件一一对应（无孤儿标签、无缺标签图片）
- 框坐标合法（`0≤cx,cy≤1`，`0<w,h≤1`）
- 无过小脏框（折算 640 输入后宽高 <8px）
- 无跨划分重名图像（帧级泄漏检查）
- 类别分布表、框尺寸直方图导出到 `reports/`

## 6 已知偏差与局限

1. **域差**：HaGRID 是众包自拍（多为前置摄像头、室内、单人手势），与本人笔记本摄像头的光照、
   距离、背景不同，实测 demo 中置信度整体偏低 0.05–0.15。
2. **类间混淆**：384p 下 one/peace（差一根手指）、like/dislike（拇指朝向）最易混；
   stop/three 等负样本与 palm/peace 高度相似，是残余误触发的主要来源。
3. **隐私**：图像含人脸。本项目只把整图作为检测输入，不做人脸识别或人脸属性分析；若需公开
   分发数据子集，须遵守 CC-BY-SA-4.0 并保留出处。
4. **单手假设**：只标注主导手，双手同时做不同手势的场景不支持。

## 7 复现命令

```powershell
# 下载（约 963 MB）
.venv\Scripts\python.exe tools\hf_download.py `
  "https://hf-mirror.com/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip" `
  "data\raw\hagrid30k.zip"

# 构建（默认 15% 负样本）
.venv\Scripts\python.exe src\build_dataset.py build --cap 3000 --neg_ratio 0.15

# 消融版（35% 负样本）
.venv\Scripts\python.exe src\build_dataset.py build --out data\hagrid_yolo_neg35 --cap 3000 --neg_ratio 0.35

# 自检
.venv\Scripts\python.exe tools\check_dataset.py
```
