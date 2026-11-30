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

### 改进火球训练数据

下面两条是不同的采集方案。要减少飞行过程中的采样间隔，可用第一条，将每次推进从 4 tick 降到 2 tick，同时维持每局最多约 240 tick 的采集范围。要保留更多小火球的像素细节，可用第二条单独提高原始渲染分辨率。增加 `--episodes` 可以采到更多独立回合的火球轨迹。

```sh
python collect.py --output data/doom-three-class-dense --episodes 100 --frame-skip 2 --frames-per-episode 120
python collect.py --output data/doom-three-class-hires --episodes 100 --resolution 1024x768
```

新采集的数据在 `tracks/` 中保存每回合的采样时间和火球对象 ID，供连续帧评测使用。训练仍读取截图和 YOLO 标签。

## 3. 启动训练

确认数据目录就绪后，从仓库根目录启动。首次训练会下载 YOLO26n 预训练权重。如果机器无法访问下载地址，可用 `--model` 指定本地的预训练权重路径。

```sh
python train.py --device 0 --epochs 50 --batch 8 --imgsz 640
```

`--device 0` 指定第一张可见 GPU，想使用第二张可以指定 `--device 1`。显存不足时先把 `--batch 8` 改为 `--batch 4`。确实要用 CPU 时，显式指定 `--device cpu`。脚本最多训练 50 轮，验证指标连续 10 轮未改善时可以提前停止。

### 对照训练

先用上面的 50 轮配置作为基线。下列命令分别测试延长训练、提高采样频率，以及使用高分辨率采集的数据。后两条需要先运行上节对应的采集命令。每组使用不同的 `--name` 保存模型和日志。

```sh
python train.py --device 0 --epochs 100 --patience 20 --batch 8 --imgsz 640 --name doom-three-class-long
python train.py --data data/doom-three-class-dense/dataset.yaml --device 0 --epochs 50 --batch 8 --imgsz 640 --name doom-three-class-dense
python train.py --data data/doom-three-class-hires/dataset.yaml --device 0 --epochs 50 --batch 8 --imgsz 640 --name doom-three-class-hires-640
python train.py --data data/doom-three-class-hires/dataset.yaml --device 0 --epochs 50 --batch 8 --imgsz 960 --name doom-three-class-hires-960
```

如果 GPU 利用率低且日志显示读图慢，可尝试 `--workers 2`。内存足够时可试 `--cache ram`，或用 `--cache disk` 缓存解码后的图像。先测每轮耗时，再决定是否沿用这些设置。

此前在 RTX 4060 Laptop 上用 4,771 张训练图跑完 50 轮，实测约 1 小时 23 分。此次运行的环境版本与仓库当前锁定版本不同。估算新任务时，用第二、三轮的训练和验证耗时乘以剩余轮数。 [三类模型测试报告](https://github.com/beigu-8-lyw/fps-yolo/blob/docs/test-results/TEST_RESULTS.md)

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
| 每轮验证集分类指标 | `runs/doom-three-class/class_metrics.csv` |
| 独立测试结果 | `runs/doom-three-class/test/` |

### 评估火球漏检和部署阈值

先用验证集扫描 `0.15`、`0.20` 和 `0.25`，根据火球召回率和每百帧误检框数选择阈值。已有三类 `best.pt` 时可以直接运行这一步。评估对照模型时，将 `--weights` 和 `--output` 改成对应运行的路径，并记录实际使用的输入尺寸。预测框按置信度从高到低，与同类真值框按 IoU 一对一匹配。

```sh
python evaluate.py --weights runs/doom-three-class/weights/best.pt --device 0 --output runs/doom-three-class/thresholds.json
```

默认用 `0.25` 对火球做详细诊断。报告按位置和尺寸给出召回率。贴边定义为框离任一边不超过 1 像素，小目标定义为折算到 640×480 后框面积小于 32×32 像素。每个漏检都记录截图名、框位置和可能原因，包括置信度不足、定位偏差、匹配冲突和没有重叠的同类候选。诊断只观察分数高于 `--score-floor` 的候选，默认 `0.01`。

如果数据包含 `tracks/`，报告还会给出火球首次检出的中位延迟、全程未检出的可见片段数，以及最长连续漏检帧数。延迟按游戏 tick 换算，反映采样帧中从首次可见到首次检出的间隔。旧数据仍可做单帧评测，时序字段为 `null`。

### 独立测试与跨场景验证

在验证集选定阈值后，用固定阈值评测独立测试集。比较不同模型时，使用相同测试帧。下例假设火球选定 `0.20`，两种敌人继续用 `0.25`。从输出 JSON 的 `0.2` 读取火球结果，从 `0.25` 读取敌人结果。

```sh
python evaluate.py --weights runs/doom-three-class/weights/best.pt --split test --device 0 --thresholds 0.20 0.25 --diagnostic-confidence 0.20 --output runs/doom-three-class/deployment-test.json
```

用 `--test-only` 单独采集未参与训练的场景。`take_cover` 可检验远程敌人和火球，缺少的类别会显示为零样本，召回率记为 `null`。

```sh
python collect.py --test-only --scenarios take_cover --episodes 30 --output data/doom-take-cover-holdout
python evaluate.py --weights runs/doom-three-class/weights/best.pt --data data/doom-take-cover-holdout/dataset.yaml --split test --device 0 --thresholds 0.20 0.25 --diagnostic-confidence 0.20 --output runs/doom-three-class/holdout.json
```

### 试跑并交付

多次运行时以终端打印的 `Best checkpoint` 路径为准。把下面的 `sample.png` 换成有可见目标的游戏截图，试跑一张图。

```sh
python predict.py --weights runs/doom-three-class/weights/best.pt --image sample.png --confidence 0.25 --imgsz 640
```

如果验证后选了更低的火球阈值，可以仅给火球设置覆盖值。例如，在上面的命令末尾附加 `--class-confidence fireball=0.20`，两种敌人仍按 `--confidence 0.25` 过滤。

JSON 中的 `class` 来自权重文件。边界框使用相对原图归一化的中心坐标和宽高。`horizontal_offset` 为负时表示目标在画面左侧，为正时表示在右侧。没有检测时返回 `"detections": []`。

交付时可打包 `best.pt`、`predict.py` 和一张样例截图。数据集与其余运行产物由 `.gitignore` 排除；推荐的交付权重 `runs/doom-three-class-hires-960/weights/best.pt` 已单独提交到仓库，推理时使用 `--imgsz 960`。
