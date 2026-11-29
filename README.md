# ViZDoom 敌人和火球检测

从 ViZDoom 内置场景采集同帧截图与真值框，微调 YOLO26n，再把截图上的预测输出为 JSON。

| 类别 ID | 预测名称 | ViZDoom 对象 |
| --- | --- | --- |
| 0 | `doom_imp` | `DoomImp`，远程攻击敌人 |
| 1 | `demon` | `Demon`，近战敌人 |
| 2 | `fireball` | `DoomImpBall`，Doom Imp 发射的飞行火球 |

## Windows 环境

使用 64 位 Python 3.12。在仓库目录打开 PowerShell。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

如果使用 NVIDIA 显卡，通过 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 选择 Windows、Pip 和兼容的 CUDA 版本，并用 `.\.venv\Scripts\python.exe -m pip` 执行生成的安装命令。然后安装项目依赖。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

## 采集与训练

默认场景 `defend_the_line` 同时包含三类对象。先采集少量回合，检查 `data/three-class-smoke/previews` 中三类边框是否对齐。

```powershell
.\.venv\Scripts\python.exe collect.py --output data/three-class-smoke --episodes 12
```

确认标注后，再采集正式数据并训练。在服务器上可以激活 `fps-yolo` Conda 环境，使用其中的 `python` 执行同样的命令。

```powershell
.\.venv\Scripts\python.exe collect.py --episodes 100
.\.venv\Scripts\python.exe train.py --epochs 50 --batch 8
```

默认数据目录是 `data/doom-three-class`。采集按回合划分训练、验证和测试集，打印各集合的分类标注数量。三组数据都包含全部三类时，脚本才会生成 `dataset.yaml`。无目标图片会作为背景样本保留。重新采集时，用 `--output` 指定空目录，再通过 `train.py --data` 指定新目录里的 `dataset.yaml`。

训练默认使用第一块可用的 CUDA 显卡，否则使用 CPU。可以用 `--device 0` 或 `--device cpu` 明确指定。显存不足时减小 `--batch`。首次训练会下载预训练权重。训练结束会打印 `best.pt` 的路径、独立测试集的整体 mAP，以及各类别的精确率、召回率和 AP。

## 预测并输出 JSON

在 `$weights` 变量中填入训练结束时打印的路径。下面以第一次正式训练的目录为例。

```powershell
$weights = 'runs/doom-three-class/weights/best.pt'
$image = (Get-ChildItem data/doom-three-class/images/test -Filter *.png | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe predict.py --weights $weights --image $image --confidence 0.25
```

输出中的 `class` 来自权重文件的类别名称。使用新的三类权重时，该字段可以用来区分两个敌人类别和火球。`bbox` 是相对原图尺寸归一化的中心坐标和宽高。`horizontal_offset` 为负表示目标偏左，为正表示偏右。画面无检测时，`detections` 为空数组。

训练结果、权重和数据集保存在训练电脑本地。更换电脑时，可以重新采集数据，也可以单独复制 `data/doom-three-class` 和模型权重。
