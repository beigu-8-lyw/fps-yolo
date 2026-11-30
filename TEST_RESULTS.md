# 三分类 YOLO 测试与对照实验报告

日期：2026-12-01
模型：YOLO26n（三类：`doom_imp`、`demon`、`fireball`）
环境：Python 3.10.16（Conda）、torch 2.5.1 + CUDA 12.1、ultralytics 8.4.216、vizdoom 1.3.2、RTX 4060 Laptop 8 GB

## 1. 摘要与最佳权重

- **推荐交付权重**：`runs/doom-three-class-hires-960/weights/best.pt`，推理时必须使用 `--imgsz 960`。
  - 验证集 mAP50-95 **0.941**（五组实验中最高）、mAP50 0.970。
  - 独立测试集 mAP50 0.963、mAP50-95 **0.927**；同测试集横向对比中 demon 精确率最高（0.996），火球精确率 0.987、误检 0.33 个/100 帧。
  - 跨场景 `take_cover` 火球召回 **0.982**（最高），doom_imp 召回 0.995。
- **轻量备选**：`runs/doom-three-class-v2/weights/best.pt`（640 输入，训练和推理都更快）。火球召回与推荐权重几乎持平（同测试集 0.872 @0.25），但整体 mAP50-95 低约 3 个百分点。
- **重要结论**：
  1. **密集采样（frame-skip 2）的收益无法迁移到标准采样帧**。dense 模型在自己的 1200 帧测试集上火球召回 0.927，但在统一的标准测试集上火球召回仅 0.860、精确率掉到 0.855（误检 4.17 个/100 帧），不建议直接部署。
  2. **单纯延长到 100 轮不能解决火球漏检**：验证 mAP 提升，但统一测试集火球召回从 0.872 降到 0.855。
  3. **高分辨率数据必须配合 `--imgsz 960`**：hires 数据只用 640 训练几乎没有收益（测试 mAP50-95 0.900，与基线 0.895 持平）。
  4. 火球漏检仍集中在**贴边和小目标**；跨场景泛化整体良好，但 `take_cover` 没有 demon，demon 的跨场景能力未验证。

## 2. 数据与实验设置

### 2.1 数据集

全部数据由 `collect.py` 用固定种子采集，按整局划分训练/验证/测试，测试回合不参与训练与选权重。

| 数据集 | 用途 | 分辨率 | 采样 | 训练/验证/测试图像 | 训练集标注（imp/demon/fireball） |
| --- | --- | --- | --- | --- | --- |
| `data/doom-three-class-v2` | 基线、100 轮 | 640×480 | skip 4，60 帧/回合 | 4,771 / 600 / 600 | 9,515 / 7,127 / 2,082 |
| `data/doom-three-class-dense` | 密集采样 | 640×480 | skip 2，120 帧/回合 | 9,590 / 1,200 / 1,200 | 22,067 / 14,839 / 4,603 |
| `data/doom-three-class-hires` | 高分辨率 | 1024×768 | skip 4，60 帧/回合 | 4,771 / 600 / 600 | 9,520 / 7,129 / 2,082 |
| `data/doom-take-cover-holdout` | 跨场景验证 | 640×480 | skip 4，60 帧/回合 | — / — / 1,679 | 测试集：6,315 / 0 / 1,213 |

新采集的数据包含 `tracks/`，可用于火球时序诊断；`take_cover` 场景没有 demon。

### 2.2 训练配置

| 运行名 | 数据 | 配置 | 最佳轮 | 训练耗时 |
| --- | --- | --- | --- | --- |
| `doom-three-class-v2`（基线） | v2 | 50 轮 / 640 | 50 | 1.42 h |
| `doom-three-class-long` | v2 | 100 轮 / patience 20 / 640 | 97 | 2.80 h |
| `doom-three-class-dense` | dense | 50 轮 / 640 | 50 | 2.80 h |
| `doom-three-class-hires-640` | hires | 50 轮 / 640 | 48 | 1.75 h |
| `doom-three-class-hires-960` | hires | 50 轮 / 960 | 48 | 2.65 h |

统一参数：YOLO26n 预训练权重、batch 8、seed 42、`workers=0`。全部 5 组训练、4 次采集和 15 次评估于 2026-11-29 17:58 至 11-30 05:43 串行完成，总计约 11.7 小时。

### 2.3 评测口径

- 新增 `evaluate.py`：同类别按 IoU 0.5 一对一贪心匹配，统计召回率、精确率、每 100 帧误检数、火球分层诊断与时序指标。
- 阈值扫描：验证集扫描 0.15 / 0.20 / 0.25；部署测试固定 0.20 / 0.25；火球详细诊断置信度 0.20。
- **统一测试集**：为公平横向比较，所有模型额外在 `data/doom-three-class-v2` 的 600 帧测试集上评测（`common-test.json`）；否则 dense 的 1200 帧测试集与其他模型的 600 帧测试集不可直接比较。

## 3. 训练结果（各模型自己的验证/测试集）

| 运行 | 验证 mAP50 | 验证 mAP50-95 | 测试 mAP50 | 测试 mAP50-95 |
| --- | --- | --- | --- | --- |
| doom-three-class-v2 | 0.959 | 0.912 | 0.960 | 0.895 |
| doom-three-class-long | **0.973** | 0.926 | 0.962 | 0.902 |
| doom-three-class-dense | 0.966 | 0.914 | **0.978** | **0.928** |
| doom-three-class-hires-640 | 0.967 | 0.921 | 0.961 | 0.900 |
| doom-three-class-hires-960 | 0.970 | **0.941** | 0.963 | 0.927 |

注意：dense 的验证/测试集有 1,200 帧，其余为 600 帧，上表跨数据集不可直接比较；dense 的高分主要来自其同分布测试集。

## 4. 统一测试集横向对比（600 帧，阈值 0.25）

| 模型 | 推理尺寸 | imp 召回/精确率 | demon 召回/精确率 | fireball 召回/精确率 | 火球误检/100 帧 |
| --- | --- | --- | --- | --- | --- |
| baseline v2 | 640 | 0.967 / 0.972 | 0.977 / 0.993 | 0.872 / 0.980 | 0.50 |
| long 100 轮 | 640 | **0.979** / 0.978 | 0.981 / 0.993 | 0.855 / 0.974 | 0.67 |
| dense | 640 | 0.972 / 0.986 | 0.980 / 0.993 | 0.860 / **0.855** | **4.17** |
| hires-640 | 640 | 0.969 / 0.979 | 0.977 / 0.994 | 0.860 / 0.987 | 0.33 |
| **hires-960** | **960** | 0.976 / 0.983 | **0.981 / 0.996** | **0.872** / 0.987 | **0.33** |

阈值 0.20 时火球召回：baseline 0.878、long 0.860、dense 0.860、hires-640 0.860、hires-960 0.872；各模型精确率与误检随之略降/略升。hires-960 在 0.20 与 0.25 下火球召回相同，说明其火球检测置信度较高，**部署推荐 0.25**。

关键解读：

- hires-960 在同测试集上综合最优：火球召回与基线并列最高，精确率更高（0.987 vs 0.980）、误检更少（0.33 vs 0.50），demon 精确率 0.996 为五组最高。
- dense 模型在自己的测试集表现最好，但在标准测试集上火球精确率仅 0.855、误检是其他模型的 8-14 倍，**存在明显的采样分布偏移**。
- long 提升了 imp 召回（0.967 → 0.979），但火球召回下降，说明延长训练主要改善容易类别，未解决火球瓶颈。
- hires-640 与基线基本相同，证实高分辨率采集需要匹配高分辨率输入。

## 5. 火球专项分析

### 5.1 验证集阈值扫描（火球召回）

| 运行 | t=0.15 | t=0.20 | t=0.25 |
| --- | --- | --- | --- |
| baseline v2 | 0.889 | 0.889 | 0.889 |
| long | **0.896** | **0.896** | 0.889 |
| dense | **0.906** | 0.903 | 0.900 |
| hires-640 | 0.889 | 0.889 | 0.889 |
| hires-960 | 0.896 | 0.896 | 0.889 |

验证集上降低阈值（0.25 → 0.15）最多只带来约 0.7 个百分点的召回提升，**阈值不是火球召回的主要杠杆**。

### 5.2 验证集火球漏检结构（诊断置信度 0.25）

| 运行 | 小火球召回 | 中/大火球召回 | 贴边召回 | 画面内召回 | 主要漏检原因 |
| --- | --- | --- | --- | --- | --- |
| baseline v2 | 0.826 | 1.000 | 1.000 | 0.870 | 定位偏差 7 / 无候选 8 |
| long | 0.826 | 1.000 | 1.000 | 0.870 | 定位偏差 5 / 无候选 6 / 置信度不足 4 |
| dense | **0.843** | 0.978 | 0.943 | 0.890 | 无候选 30 / 定位偏差 24 / 低置信 5 / 匹配冲突 5 |
| hires-640 | 0.826 | 1.000 | 1.000 | 0.871 | 定位偏差 9 / 无候选 5 |
| hires-960 | 0.826 | 1.000 | 1.000 | 0.871 | 定位偏差 9 / 无候选 2 / 置信度不足 4 |

验证集上小火球召回只有 0.83 左右，是主要短板；贴边样本在验证集只有 20 个且全部检出，但在更大的统一测试集上贴边是最难的分层（见下）。

### 5.3 统一测试集火球分层与漏检原因（诊断置信度 0.20）

| 运行 | 小目标召回 | 中/大目标召回 | 贴边召回 | 画面内召回 | 可见片段/全程未检出 | 最长连续漏检（帧） |
| --- | --- | --- | --- | --- | --- | --- |
| baseline v2 | 0.893 | 0.855 | 0.797 | 0.920 | 26 / 3 | 2 |
| long | 0.864 | 0.855 | 0.763 | 0.912 | 26 / 5 | 3 |
| dense | 0.874 | 0.841 | 0.763 | 0.912 | 26 / 4 | 3 |
| hires-640 | 0.864 | 0.855 | 0.780 | 0.903 | 26 / 4 | 3 |
| hires-960 | 0.893 | 0.841 | 0.780 | 0.920 | 26 / 3 | 3 |

- 统一测试集上**贴边火球召回最低（0.76–0.80）**，其次是中/大风球；小目标召回 0.86–0.89。
- 每个模型的 26 个可见火球片段中，仍有 3–5 个全程未检出；首次检出中位延迟为 0 个游戏 tick（多数片段第一帧即检出）。
- 漏检原因以**定位偏差、无候选、低置信度**为主，跨类误判很少。

## 6. 跨场景验证（take_cover，1,679 帧，阈值 0.25）

| 模型 | imp 召回/精确率 | imp 误检/100 帧 | fireball 召回/精确率 | fireball 误检/100 帧 |
| --- | --- | --- | --- | --- |
| baseline v2 | 0.994 / 0.997 | 1.25 | 0.972 / 0.999 | 0.06 |
| long | **0.995** / 0.997 | 1.07 | 0.971 / **1.000** | **0.00** |
| dense | 0.994 / 0.997 | 1.07 | 0.971 / 0.998 | 0.12 |
| hires-640 | 0.994 / 0.997 | 1.31 | 0.966 / 0.997 | 0.18 |
| hires-960 | **0.995** / 0.997 | 1.13 | **0.982** / 0.997 | 0.24 |

- 五个模型在未见场景上泛化都很好，imp 召回 ≥0.994，火球召回 ≥0.966。
- hires-960 火球召回最高（0.982）；baseline/long/dense 的误检更低。
- 该场景没有 demon，demon 的跨场景能力仍需补充数据验证。

## 7. 痛点与改进方向

1. **火球漏检仍是核心短板**：标准测试集召回 0.86–0.88，贴边火球召回只有 0.76–0.80；小火球在验证集召回约 0.83。定位偏差（IoU 不足）是主要失败模式。
2. **密集采样收益不可迁移**：dense 模型在自身分布上火球召回 0.927，但标准帧测试掉到 0.860 且误检激增。若要利用密集采样，建议混合采样训练（同一模型同时见 skip 2 与 skip 4 帧），或仅把 dense 用于密集帧部署。
3. **高分辨率需要匹配输入尺寸**：hires 数据 + `imgsz 960` 才有效；`imgsz 640` 训练几乎没有收益。
4. **延长训练只改善容易类别**：100 轮提升 imp 召回和验证 mAP，但火球召回下降；需要数据层面的改进而非单纯加轮次。
5. **困难样本覆盖不足**：每模型 26 个可见火球片段中仍有 3–5 个全程漏检，贴边/小目标样本在验证集占比低（贴边仅 20 个），建议扩充困难子集。
6. **类别不均衡**：训练集火球框 2,082（v2/hires）vs imp 9,515；密集数据提升到 4,603，但干扰了标准帧表现。
7. **训练吞吐**：`workers=0` 下 1.4 万帧规模曾出现数据加载降速；大规模数据建议测试 `--workers 2` / `--cache ram`。
8. **评测覆盖**：demon 只在 `defend_the_line` 出现，跨场景验证缺少 demon；建议增加含 demon 的未见场景。

## 8. 最佳权重与使用说明

### 8.1 推荐权重

| 项 | 值 |
| --- | --- |
| 权重文件 | `runs/doom-three-class-hires-960/weights/best.pt`（已提交到仓库） |
| 训练数据 | `data/doom-three-class-hires`（1024×768 采集） |
| 推理输入尺寸 | **960**（必须与训练尺寸一致，640 会损失精度） |
| 推荐置信度 | 0.25（敌人类与火球统一）；火球召回敏感时可设 `fireball=0.20` |
| 类别 ID | 0 = `doom_imp`，1 = `demon`，2 = `fireball` |

该权重是五次实验中验证集 mAP50-95 最高（0.941）、同测试集综合最优、跨场景火球召回最高（0.982）的模型。

### 8.2 单图预测

```sh
python predict.py \
  --weights runs/doom-three-class-hires-960/weights/best.pt \
  --image <游戏截图.png> \
  --confidence 0.25 \
  --imgsz 960 \
  --device 0
```

- 若希望优先保证火球召回，可附加 `--class-confidence fireball=0.20`，其余类别仍按 0.25 过滤。
- `--device` 默认 `cpu`；有 CUDA 时建议显式指定 `--device 0`。
- 输出 JSON：`bbox` 为相对原图归一化的中心坐标和宽高；`horizontal_offset = cx - 0.5`，负值偏左、正值偏右；无检测时返回空数组：

```json
{
  "image": "sample.png",
  "detections": [
    {
      "class": "fireball",
      "confidence": 0.89,
      "bbox": {"cx": 0.443, "cy": 0.506, "w": 0.015, "h": 0.025},
      "horizontal_offset": -0.057
    }
  ]
}
```

### 8.3 数据集级评测

```sh
python evaluate.py \
  --weights runs/doom-three-class-hires-960/weights/best.pt \
  --data data/doom-three-class-v2/dataset.yaml \
  --split test --device 0 --imgsz 960 \
  --thresholds 0.20 0.25 --diagnostic-confidence 0.20 \
  --output runs/doom-three-class-hires-960/common-test.json
```

### 8.4 备选权重

| 权重 | 适用场景 | 说明 |
| --- | --- | --- |
| `runs/doom-three-class-v2/weights/best.pt` | 要求 640 输入、推理更快 | 同测试集火球召回 0.872、精确率 0.980，整体 mAP50-95 0.895 |
| `runs/doom-three-class-long/weights/best.pt` | 敌人（imp）召回优先 | imp 召回 0.979 最高，但火球召回 0.855 |
| `runs/doom-three-class-dense/weights/best.pt` | 仅限与训练分布一致的密集采样帧 | 标准帧上误检高（4.17/100 帧），不建议通用部署 |
| `runs/doom-three-class-hires-640/weights/best.pt` | 不推荐 | 相比基线无明显收益 |

## 9. 复现步骤

```sh
# 数据采集（带 tracks/）
python collect.py --output data/doom-three-class-v2 --episodes 100
python collect.py --output data/doom-three-class-dense --episodes 100 --frame-skip 2 --frames-per-episode 120
python collect.py --output data/doom-three-class-hires --episodes 100 --resolution 1024x768
python collect.py --test-only --scenarios take_cover --episodes 30 --output data/doom-take-cover-holdout

# 训练
python train.py --data data/doom-three-class-v2/dataset.yaml --device 0 --epochs 50 --batch 8 --imgsz 640 --name doom-three-class-v2
python train.py --data data/doom-three-class-v2/dataset.yaml --device 0 --epochs 100 --patience 20 --batch 8 --imgsz 640 --name doom-three-class-long
python train.py --data data/doom-three-class-dense/dataset.yaml --device 0 --epochs 50 --batch 8 --imgsz 640 --name doom-three-class-dense
python train.py --data data/doom-three-class-hires/dataset.yaml --device 0 --epochs 50 --batch 8 --imgsz 640 --name doom-three-class-hires-640
python train.py --data data/doom-three-class-hires/dataset.yaml --device 0 --epochs 50 --batch 8 --imgsz 960 --name doom-three-class-hires-960

# 评估（以推荐模型为例；其余模型替换 --weights 与 --output）
python evaluate.py --weights runs/doom-three-class-hires-960/weights/best.pt --data data/doom-three-class-hires/dataset.yaml --device 0 --imgsz 960 --output runs/doom-three-class-hires-960/thresholds.json
python evaluate.py --weights runs/doom-three-class-hires-960/weights/best.pt --data data/doom-three-class-hires/dataset.yaml --split test --device 0 --imgsz 960 --thresholds 0.20 0.25 --diagnostic-confidence 0.20 --output runs/doom-three-class-hires-960/deployment-test.json
python evaluate.py --weights runs/doom-three-class-hires-960/weights/best.pt --data data/doom-take-cover-holdout/dataset.yaml --split test --device 0 --imgsz 960 --thresholds 0.20 0.25 --diagnostic-confidence 0.20 --output runs/doom-three-class-hires-960/holdout.json
python evaluate.py --weights runs/doom-three-class-hires-960/weights/best.pt --data data/doom-three-class-v2/dataset.yaml --split test --device 0 --imgsz 960 --thresholds 0.20 0.25 --diagnostic-confidence 0.20 --output runs/doom-three-class-hires-960/common-test.json
```

## 10. 产物清单

| 产物 | 路径 |
| --- | --- |
| 推荐权重 | `runs/doom-three-class-hires-960/weights/best.pt` |
| 各运行权重 | `runs/doom-three-class-{v2,long,dense,hires-640,hires-960}/weights/` |
| 每轮训练/验证记录 | 各运行目录下 `results.csv` |
| 每轮分类指标 | 各运行目录下 `class_metrics.csv` |
| 验证集阈值扫描 | 各运行目录下 `thresholds.json` |
| 独立测试结果 | 各运行目录下 `deployment-test.json` |
| 跨场景结果 | 各运行目录下 `holdout.json` |
| 统一测试集结果 | 各运行目录下 `common-test.json` |
| 测试集可视化 | 各运行目录下 `test/`（PR 曲线、混淆矩阵等） |
| 流水线日志 | `runs/experiments/status.log`、`runs/experiments/logs/` |
| 数据集 | `data/doom-three-class-v2/`、`data/doom-three-class-dense/`、`data/doom-three-class-hires/`、`data/doom-take-cover-holdout/` |

数据集与其余运行产物由 `.gitignore` 排除，保存在训练机器本地；推荐的交付权重 `runs/doom-three-class-hires-960/weights/best.pt` 已作为例外提交到仓库。交付时可将该权重、`predict.py` 和一张样例截图打包。
