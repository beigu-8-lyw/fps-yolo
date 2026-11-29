# ViZDoom 三类目标检测训练

用 ViZDoom 生成带标注的游戏截图，微调 YOLO26n，在独立测试回合评估模型。训练产出的 `best.pt` 可以交给 `predict.py`，把截图中的目标转成 JSON。

| 类别 ID | JSON 类别名 | ViZDoom 对象 |
| --- | --- | --- |
| 0 | `doom_imp` | `DoomImp`，远程敌人 |
| 1 | `demon` | `Demon`，近战敌人 |
| 2 | `fireball` | `DoomImpBall`，Doom Imp 发射的飞行火球 |

## 1. 配置训练环境

这些命令适用于 Windows 和 Linux。Windows 上使用 Anaconda Prompt 或已初始化 Conda 的 PowerShell。已克隆仓库或已建环境时，直接进入目录并激活环境。

```sh
git clone https://github.com/beigu-8-lyw/fps-yolo.git
cd fps-yolo
conda create -n fps-yolo python=3.12 pip -y
conda activate fps-yolo
```

用 NVIDIA 显卡训练时，先在这个环境安装支持 CUDA 的 PyTorch。按操作系统和驱动选择对应的 Pip 安装命令，再安装仓库依赖。 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)

```sh
python -m pip install -r requirements.txt
```

在启动 GPU 训练前，确认 PyTorch 能在目标 GPU 上完成一次实际运算。

```sh
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda:0').item())"
```

最后一行应输出 `1.0`。如果 `nvidia-smi` 报设备错误，先检查服务器驱动和显卡状态。如果 `nvidia-smi` 正常但 `torch.version.cuda` 是 `None`，检查当前环境是否装了 CPU 版 PyTorch。

## 2. 采集三类数据

默认场景 `defend_the_line` 同时包含两种敌人和飞行火球。先采集一小批截图，在 `data/three-class-smoke/previews` 查看彩色边界框，确认类别和位置正确。

```sh
python collect.py --output data/three-class-smoke --episodes 12
```

然后采集正式数据。按默认的每回合最多 60 帧设置，本项目的 100 回合实测生成了 6,000 张图，其中训练、验证、测试集分别为 4,800、600、600 张。

```sh
python collect.py --episodes 100
```

脚本按整局划分数据，避免同一回合的相邻帧跨集合。它会打印各集合的分类标注数量，所有集合都含有三类标注后才生成 `data/doom-three-class/dataset.yaml`。如果需要重采，用 `--output` 指定空目录，并在训练时用 `--data` 指定相应的 YAML。换机器时可以直接复制整个 `data/doom-three-class` 目录。

## 3. 启动训练

确认数据目录就绪后，从仓库根目录启动。首次训练会下载 YOLO26n 预训练权重。如果机器无法访问下载地址，可用 `--model` 指定本地的预训练权重路径。

```sh
python train.py --device 0 --epochs 50 --batch 8 --imgsz 640
```

`--device 0` 指定第一张可见 GPU，想使用第二张可以指定 `--device 1`。显存不足时先把 `--batch 8` 改为 `--batch 4`。确实要用 CPU 时，显式指定 `--device cpu`。脚本最多训练 50 轮，验证指标连续 10 轮未改善时可以提前停止。

在 Windows RTX 4060 Laptop 上，按上述数据量和参数可先预留约 3–6 小时。跑完第 2、3 轮后，用每轮训练和验证的实测耗时乘以剩余轮数更新估计。

### 通过 SSH 在 Linux 服务器上运行

在远程仓库目录创建 `tmux` 会话，在会话里激活环境并启动训练。用 `Ctrl+B` 再按 `D` 可分离会话。重新连接后用 `tmux attach -t fps-yolo-train` 查看进度。

```bash
tmux new -s fps-yolo-train
```

在新会话中运行以下命令。若使用另一块 GPU，改成 CUDA 检查通过的设备编号。

```bash
conda activate fps-yolo
mkdir -p runs
set -o pipefail
python -u train.py --device 0 --epochs 50 --batch 8 --imgsz 640 2>&1 | tee -a runs/three-class-train.log
```

## 4. 检查结果和交付权重

训练结束后，脚本加载验证集上表现最好的 `best.pt`，在独立测试集上输出 mAP50、mAP50–95，以及三类各自的精确率、召回率和 AP。查看整体分数时，也单独检查 `fireball` 的召回率。

| 产物 | 第一次默认训练的路径 |
| --- | --- |
| 交付用权重 | `runs/doom-three-class/weights/best.pt` |
| 最后一轮权重 | `runs/doom-three-class/weights/last.pt` |
| 每轮训练和验证记录 | `runs/doom-three-class/results.csv` |
| 独立测试结果 | `runs/doom-three-class/test/` |

多次运行时以终端打印的 `Best checkpoint` 路径为准。把下面的 `sample.png` 换成有可见目标的游戏截图，试跑一张图。

```sh
python predict.py --weights runs/doom-three-class/weights/best.pt --image sample.png --confidence 0.25 --imgsz 640
```

JSON 中的 `class` 来自权重文件。边界框使用相对原图归一化的中心坐标和宽高。`horizontal_offset` 为负时表示目标在画面左侧，为正时表示在右侧。没有检测时返回 `"detections": []`。

交付时可打包 `best.pt`、`predict.py` 和一张样例截图。数据集、运行目录和权重由 `.gitignore` 排除，保存在训练机器上。
