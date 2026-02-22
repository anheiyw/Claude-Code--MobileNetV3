# MobileNetV3 图像分类项目

## 项目概述

本项目基于 **PyTorch** 和 **torchvision** 官方实现的 MobileNetV3，对 **Oxford Flowers 102（牛津花卉102类）** 数据集进行图像分类训练和测试。

### 环境要求

- **操作系统**: Windows 10/11
- **Python**: 3.8
- **深度学习框架**: PyTorch 1.10+ / torchvision 0.11+

## 目录结构

```
MobileNetV3/
├── README.md                    # 项目说明文档
├── requirements.txt             # Python依赖包
├── config.py                    # 配置文件（超参数、路径等）
│
├── utils/                       # 工具函数
│   ├── __init__.py
│   ├── dataset.py               # 数据集加载（Flowers102）
│   ├── metrics.py               # 评估指标计算
│   └── visualizer.py            # 可视化工具
│
├── train.py                     # 训练脚本
├── test.py                      # 测试/推理脚本
│
├── checkpoints/                 # 模型检查点保存目录
└── logs/                        # 训练日志目录（TensorBoard）
```

## 数据集说明

### Oxford Flowers 102

牛津花卉数据集是常用的图像分类基准数据集：

| 属性 | 说明 |
|------|------|
| **类别数** | 102 种花卉类别 |
| **图像数量** | 8,189 张训练图像 |
| **图像尺寸** | 不固定，通常调整为 224x224 |
| **数据来源** | torchvision.datasets 自动下载 |

### 花卉类别示例

包括：玫瑰、向日葵、郁金香、雏菊、蒲公英、水仙花等102个常见花卉品种。

## 快速开始

### 1. 环境安装

```cmd
# 创建虚拟环境（推荐）
python -m venv venv

# 激活虚拟环境
venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 验证环境

```cmd
python -c "import torch; import torchvision; print(f'PyTorch: {torch.__version__}'); print(f'torchvision: {torchvision.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

### 3. 配置参数

编辑 `config.py` 设置训练参数：

```python
# 数据配置
NUM_CLASSES = 102               # Flowers102 类别数
IMAGE_SIZE = 224                # 输入图像尺寸
DOWNLOAD_DATA = True            # 首次运行自动下载数据集

# 训练配置
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 50

# 模型配置
MODEL_TYPE = 'large'            # 'small' 或 'large'
USE_PRETRAINED = True           # 使用ImageNet预训练权重
```

### 4. 训练模型

```cmd
python train.py
```

支持命令行参数：

```cmd
# 指定模型类型和训练轮数
python train.py --model large --epochs 50

# 调整批次大小和学习率
python train.py --batch-size 64 --lr 0.0001

# 使用Small模型
python train.py --model small --epochs 100
```

### 5. 测试/推理

```cmd
# 在测试集上评估
python test.py --checkpoint checkpoints/best_model.pth

# 单张图像推理
python test.py --image path/to/flower.jpg --checkpoint checkpoints/best_model.pth

# 查看预测概率（Top-K）
python test.py --image path/to/flower.jpg --checkpoint checkpoints/best_model.pth --topk 5
```

### 6. 查看训练日志

```cmd
# 启动TensorBoard
tensorboard --logdir=logs

# 浏览器打开: http://localhost:6006
```

## 配置选项 (config.py)

| 参数 | 说明 | 默认值 |
|------|------|--------|
| **数据配置** |||
| `NUM_CLASSES` | 分类类别数 (Flowers102=102) | 102 |
| `IMAGE_SIZE` | 输入图像尺寸 | 224 |
| `DOWNLOAD_DATA` | 是否自动下载数据集 | True |
| **模型配置** |||
| `MODEL_TYPE` | 模型类型 ('small' 或 'large') | 'large' |
| `USE_PRETRAINED` | 使用ImageNet预训练权重 | True |
| `DROPOUT_RATE` | Dropout比例 | 0.2 |
| **训练配置** |||
| `BATCH_SIZE` | 批次大小 | 32 |
| `LEARNING_RATE` | 学习率 | 0.001 |
| `EPOCHS` | 训练轮数 | 50 |
| `WEIGHT_DECAY` | 权重衰减 (L2正则化) | 1e-4 |
| `MOMENTUM` | SGD动量 | 0.9 |

## 命令行参数

### train.py

| 参数 | 说明 | 示例 |
|------|------|------|
| `--model` | 模型类型 (small/large) | `--model large` |
| `--epochs` | 训练轮数 | `--epochs 50` |
| `--batch-size` | 批次大小 | `--batch-size 32` |
| `--lr` | 学习率 | `--lr 0.001` |
| `--pretrained` | 是否使用预训练 | `--pretrained` / `--no-pretrained` |
| `--checkpoint` | 恢复训练的检查点路径 | `--checkpoint checkpoints/epoch_20.pth` |

### test.py

| 参数 | 说明 | 示例 |
|------|------|------|
| `--checkpoint` | 模型检查点路径（必需） | `--checkpoint checkpoints/best_model.pth` |
| `--image` | 单张图像推理路径 | `--image flower.jpg` |
| `--topk` | 显示Top-K预测结果 | `--topk 5` |
| `--output` | 结果输出目录 | `--output results/` |

## torchvision 官方模型调用

本项目使用 PyTorch 官方提供的 MobileNetV3 实现：

```python
import torchvision.models as models

# MobileNetV3-Large (默认)
model = models.mobilenet_v3_large(pretrained=True)

# MobileNetV3-Small
model = models.mobilenet_v3_small(pretrained=True)

# 修改分类头以适配 Flowers102 (102类)
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 102)
```

### 官方模型对比

| 模型 | 参数量 | 预训练 Top-1 | 推荐场景 |
|------|--------|-------------|----------|
| mobilenet_v3_small | 2.5M | 67.4% | 极速推理 |
| mobilenet_v3_large | 5.5M | 75.2% | 精度优先 |

## 预期输出

### 训练过程

```
============================================================
MobileNetV3-Large Training on Flowers102
============================================================
Using device: cuda (NVIDIA GeForce RTX 3090)
Model: MobileNetV3-Large
Pretrained: True
Train samples: 6149 | Val samples: 1020 | Test samples: 1020
============================================================

Epoch [1/50]
------------------------------------------------------------
Train: [====================] 100% (6149/6149) | Loss: 2.1453 | Acc: 52.30%
Val:   [====================] 100% (1020/1020) | Loss: 1.2341 | Acc: 68.50%
[Best] Val accuracy improved to 68.50%
Checkpoint saved: checkpoints/best_model.pth

Epoch [2/50]
------------------------------------------------------------
Train: [====================] 100% (6149/6149) | Loss: 1.0234 | Acc: 72.80%
Val:   [====================] 100% (1020/1020) | Loss: 0.8765 | Acc: 78.20%
[Best] Val accuracy improved to 78.20%
Checkpoint saved: checkpoints/best_model.pth
...
```

### 测试结果

```
============================================================
MobileNetV3 Test Evaluation
============================================================
Loading model: checkpoints/best_model.pth
Model loaded successfully!

Test Results:
------------------------------------------------------------
Loss:          0.4523
Accuracy:      88.50%
Precision:     87.20%
Recall:        86.80%
F1-Score:      87.00%

Top-5 Accuracy: 98.20%
------------------------------------------------------------

Top-5 Flower Class Predictions for sample image:
------------------------------------------------------------
1. rose (92.34%)
2. tulip (4.21%)
3. daisy (1.87%)
4. sunflower (0.98%)
5. dandelion (0.60%)
```

## 技术细节

### 数据增强策略

| 阶段 | 增强操作 |
|------|----------|
| **训练集** | RandomResizedCrop, RandomHorizontalFlip, ColorJitter, RandomRotation, Normalize |
| **验证/测试集** | Resize, CenterCrop, Normalize |

### 优化策略

- **优化器**: AdamW (Adaptive Moment Estimation with decoupled weight decay)
- **学习率调度**: CosineAnnealingLR (余弦退火)
- **损失函数**: CrossEntropyLoss (标签平滑可选)
- **早停机制**: 验证准确率连续10轮不提升则停止
- **混合精度训练**: AMP (Automatic Mixed Precision) 加速

### 花卉类别名称映射

数据集包含的102类花卉索引对应名称（部分）：

| 索引 | 英文名称 | 索引 | 英文名称 |
|------|----------|------|----------|
| 0 | pink primrose | 1 | hard-leaved pocket orchid |
| 2 | canterbury bells | 3 | sweet pea |
| ... | ... | ... | ... |

完整类别列表见 `utils/flower_names.py`

## 常见问题

### Q1: CUDA out of memory 错误
**A**: 减小 `BATCH_SIZE`，或使用 MobileNetV3-Small 模型

### Q2: 数据集下载缓慢
**A**: 设置 `DOWNLOAD_DATA = False`，手动下载后放到 `./data/flowers-102` 目录

### Q3: 如何使用CPU训练
**A**: 在 `config.py` 中设置 `DEVICE = 'cpu'`

### Q4: 恢复训练
**A**: 使用 `python train.py --checkpoint checkpoints/epoch_20.pth`

## 参考资料

- [MobileNetV3论文](https://arxiv.org/abs/1905.02244) - Searching for MobileNetV3
- [Oxford Flowers 102数据集](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)
- [torchvision.models 文档](https://pytorch.org/vision/stable/models.html)
- [PyTorch官方文档](https://pytorch.org/docs/)

## License

MIT License
