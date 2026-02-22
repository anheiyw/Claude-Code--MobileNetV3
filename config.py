"""
MobileNetV3 配置文件
基于 torchvision 官方实现，用于 Oxford Flowers 102 分类任务
环境: Windows + Python 3.8 + PyTorch
"""

# ============== 数据配置 (Oxford Flowers 102) ==============
NUM_CLASSES = 102  # Flowers102 固定为102类
IMAGE_SIZE = 224
# 数据集已放在本地 data/flowers-102/ 目录
# 如果缺少 setid.mat 文件，设为 True 让 torchvision 自动下载
DOWNLOAD_DATA = False
DATA_ROOT = './data'  # 数据集根目录

# 数据集划分（Flowers102官方划分）
# 训练集: 1020张 | 验证集: 1020张 | 测试集: 6149张
USE_OFFICIAL_SPLIT = True

# ============== 模型配置 ==============
MODEL_TYPE = 'large'  # 'small' 或 'large'
USE_PRETRAINED = True  # 使用ImageNet预训练权重（推荐）
DROPOUT_RATE = 0.2

# ============== 训练配置 ==============
BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows下建议设为0避免多进程问题
EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

# 优化器配置
OPTIMIZER = 'adamw'  # 'adamw', 'adam', 'sgd'
MOMENTUM = 0.9  # SGD动量

# 学习率调度
LR_SCHEDULER = 'cosine'  # 'cosine', 'step', 'plateau'
MIN_LR = 1e-6  # 最小学习率
T_MAX = 50  # Cosine退火周期

# StepLR参数
STEP_SIZE = 15
GAMMA = 0.1

# 早停配置
EARLY_STOPPING = True
PATIENCE = 10  # 验证准确率多少轮不提升时停止

# ============== 检查点配置 ==============
CHECKPOINT_DIR = './checkpoints'
SAVE_FREQ = 5  # 每N轮保存一次
SAVE_BEST_ONLY = True  # 仅保存最佳模型
RESUME_TRAINING = False  # 是否从检查点恢复训练
RESUME_CHECKPOINT = None  # 检查点路径

# ============== 日志配置 ==============
LOG_DIR = './logs'
TENSORBOARD = True
PRINT_FREQ = 20  # 每N个batch打印一次

# ============== 设备配置 ==============
DEVICE = 'cuda'  # 'cuda' 或 'cpu'
SEED = 42  # 随机种子，保证可复现性

# ============== 测试配置 ==============
TEST_BATCH_SIZE = 32
NUM_TEST_SAMPLES = 10  # 可视化预测结果的样本数
TOPK = 5  # Top-K准确率

# ============== 数据增强配置 ==============
# 训练集增强
TRAIN_AUGMENT = {
    'random_resized_crop': True,
    'random_horizontal_flip': True,
    'random_vertical_flip': False,
    'random_rotation': 15,  # 旋转角度范围
    'color_jitter': True,
    'brightness': 0.3,
    'contrast': 0.3,
    'saturation': 0.3,
    'hue': 0.1,
}

# 验证/测试集（仅标准化）
TEST_AUGMENT = {
    'resize': 256,
    'center_crop': 224,
}

# ImageNet标准化参数
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# ============== 混合精度训练 ==============
USE_AMP = True  # 使用Automatic Mixed Precision加速训练

# ============== 标签平滑 ==============
LABEL_SMOOTHING = 0.1  # 标签平滑系数
