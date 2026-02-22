"""
MobileNetV3 模型结构详解
基于 PyTorch torchvision 官方实现

MobileNetV3 有两个版本:
- Small: 轻量级，参数约 2.5M，适合移动设备
- Large: 精度优先，参数约 5.5M
"""

import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url


# ============== 基础模块 ==============

class HardSwish(nn.Module):
    """H-Swish 激活函数: x * ReLU6(x+3) / 6"""
    def __init__(self, inplace=False):
        super(HardSwish, self).__init__()
        self.relu6 = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return x * self.relu6(x + 3) / 6


class SqueezeExcitation(nn.Module):
    """SE (Squeeze-and-Excitation) 模块"""
    def __init__(self, in_channels, reduced_dim):
        super(SqueezeExcitation, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),           # Squeeze: 全局平均池化
            nn.Conv2d(in_channels, reduced_dim, 1),  # 降维
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_dim, in_channels, 1),  # 升维
            HardSwish(inplace=True),
        )

    def forward(self, x):
        return x * self.se(x).sigmoid()


class ConvBNActivation(nn.Module):
    """标准卷积单元: Conv2d + BatchNorm + 激活"""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0,
                 groups=1, norm_layer=None, activation_layer=None):
        super(ConvBNActivation, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if activation_layer is None:
            activation_layer = nn.ReLU6

        self.cba = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding,
                     groups=groups, bias=False),
            norm_layer(out_channels),
            activation_layer(inplace=True)
        )

    def forward(self, x):
        return self.cba(x)


class InvertedResidual(nn.Module):
    """
    倒残差结构 (Inverted Residual / bneck)

    结构:
    1x1 Conv (扩展) → 3x3/5x5 DW Conv → SE模块 → 1x1 Conv (压缩) → 残差连接
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 exp_channels, se_ratio, activation):
        super(InvertedResidual, self).__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []

        # 1x1 逐点卷积 (扩展通道)
        if exp_channels != in_channels:
            layers.append(ConvBNActivation(
                in_channels, exp_channels, kernel_size=1, stride=1,
                activation_layer=HardSwish if activation == 'HS' else nn.ReLU
            ))

        # 深度可分离卷积
        # depthwise + batchnorm + activation
        layers.append(ConvBNActivation(
            exp_channels, exp_channels, kernel_size=kernel_size,
            stride=stride, padding=kernel_size//2, groups=exp_channels,
            activation_layer=HardSwish if activation == 'HS' else nn.ReLU
        ))

        # SE 模块 (可选)
        if se_ratio > 0:
            reduced_dim = max(1, int(exp_channels * se_ratio))
            layers.append(SqueezeExcitation(exp_channels, reduced_dim))

        # 1x1 逐点卷积 (压缩通道，无激活)
        layers.append(nn.Conv2d(exp_channels, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        else:
            return self.block(x)


# ============== MobileNetV3-Small 架构配置 ==============
#
# 重要说明: 这些配置是 NAS (Neural Architecture Search) 搜索的最终结果
#
# NAS 搜索过程:
# 1. 定义搜索空间 (卷积核大小、激活函数、SE模块等)
# 2. 使用强化学习/进化算法搜索最优架构
# 3. 在真实设备上测量推理延迟
# 4. 多目标优化: 准确率 + 延迟 + 参数量
# 5. 人工微调 (引入HardSwish、调整SE位置等)
#
# 因此，下面的每个层的配置不是人工指定的，而是 NAS 自动搜索出来的！
#
# 格式: [in_ch, out_ch, kernel, stride, exp_ch, se_ratio, activation]
# - in_ch: 输入通道数
# - out_ch: 输出通道数
# - kernel: 卷积核大小 (3 或 5) ← NAS 搜索决定
# - stride: 步长 (1 或 2)
# - exp_ch: 扩展通道数 ← NAS 搜索决定
# - se_ratio: SE模块压缩比例 (0表示不使用SE) ← NAS 搜索决定
# - activation: 激活函数 ('HS'=HardSwish, 'RE'=ReLU) ← NAS 搜索 + 人工调整

MOBILENET_V3_SMALL_CFG = [
    # 第一层: 16→16, 3x3, s=2
    [16, 16, 3, 2, 16, 0.0, 'RE'],

    # bneck 块
    [16, 24, 3, 2, 72, 0.0, 'RE'],   # s=2 降采样
    [24, 24, 3, 1, 88, 0.0, 'RE'],   # s=1
    [24, 40, 5, 2, 96, 0.25, 'HS'],  # s=2, 使用5x5, SE, HardSwish
    [40, 40, 5, 1, 240, 0.25, 'HS'],
    [40, 40, 5, 1, 240, 0.25, 'HS'],
    [40, 48, 5, 1, 120, 0.25, 'HS'],
    [48, 48, 5, 1, 144, 0.25, 'HS'],
    [48, 96, 5, 2, 288, 0.25, 'HS'],  # s=2 降采样
    [96, 96, 5, 1, 576, 0.25, 'HS'],
    [96, 96, 5, 1, 576, 0.25, 'HS'],
]

# ============== MobileNetV3-Large 架构配置 ==============
#
# 同样是 NAS 搜索结果，但搜索目标是更高精度 (而非最小延迟)
# 因此 Large 有更多层、更大通道数、更多 SE 模块

MOBILENET_V3_LARGE_CFG = [
    # 第一层: 16→16, 3x3, s=2
    [16, 16, 3, 1, 16, 0.0, 'RE'],
    [16, 24, 3, 2, 64, 0.0, 'RE'],
    [24, 24, 3, 1, 72, 0.0, 'RE'],

    [24, 40, 5, 2, 72, 0.25, 'RE'],
    [40, 40, 5, 1, 120, 0.25, 'RE'],

    [40, 80, 3, 2, 240, 0.0, 'HS'],
    [80, 80, 3, 1, 200, 0.0, 'HS'],
    [80, 80, 3, 1, 184, 0.0, 'HS'],
    [80, 80, 3, 1, 184, 0.0, 'HS'],

    [80, 112, 3, 1, 480, 0.25, 'HS'],
    [112, 112, 3, 1, 672, 0.25, 'HS'],

    [112, 160, 5, 2, 672, 0.25, 'HS'],
    [160, 160, 5, 1, 960, 0.25, 'HS'],
    [160, 160, 5, 1, 960, 0.25, 'HS'],

    [160, 960, 5, 1, 960, 0.25, 'HS'],
]


# ============== MobileNetV3 完整模型 ==============

class MobileNetV3(nn.Module):
    def __init__(self, model_type='small', num_classes=1000, width_mult=1.0):
        super(MobileNetV3, self).__init__()

        # 选择配置
        if model_type == 'small':
            cfg = MOBILENET_V3_SMALL_CFG
            last_channels = 1024
        elif model_type == 'large':
            cfg = MOBILENET_V3_LARGE_CFG
            last_channels = 1280
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # 应用宽度倍数
        def _make_divisible(v, divisor=8):
            return max(divisor, int(v * width_mult + divisor / 2) // divisor * divisor)

        # 构建特征提取层
        features = []

        # 初始卷积层
        input_channels = 3
        first_conv_out = _make_divisible(16)
        features.append(ConvBNActivation(
            input_channels, first_conv_out, kernel_size=3, stride=2, padding=1
        ))
        input_channels = first_conv_out

        # 构建 bneck 块
        for c in cfg:
            in_ch = _make_divisible(input_channels)
            out_ch = _make_divisible(c[1])
            kernel = c[2]
            stride = c[3]
            exp_ch = _make_divisible(c[4])
            se_ratio = c[5]
            activation = c[6]

            features.append(InvertedResidual(
                in_ch, out_ch, kernel, stride, exp_ch, se_ratio, activation
            ))
            input_channels = c[1]

        # 最后的卷积层
        last_conv_in = _make_divisible(input_channels)
        last_conv_out = _make_divisible(last_channels)
        features.append(ConvBNActivation(
            last_conv_in, last_conv_out, kernel_size=1, stride=1
        ))

        self.features = nn.Sequential(*features)

        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(last_conv_out, last_conv_out),
            HardSwish(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(last_conv_out, num_classes),
        )

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # 特征提取
        x = self.features(x)           # (N, C, H, W)
        x = self.avgpool(x)            # (N, C, 1, 1)
        x = torch.flatten(x, 1)        # (N, C)

        # 分类
        x = self.classifier(x)         # (N, num_classes)
        return x


# ============== 模型创建函数 ==============

def mobilenet_v3_small(pretrained=False, num_classes=1000):
    """MobileNetV3-Small: 轻量级模型"""
    model = MobileNetV3(model_type='small', num_classes=num_classes)

    if pretrained:
        # 加载 ImageNet 预训练权重
        url = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
        state_dict = load_state_dict_from_url(url, progress=True)
        model.load_state_dict(state_dict)

    return model


def mobilenet_v3_large(pretrained=False, num_classes=1000):
    """MobileNetV3-Large: 高精度模型"""
    model = MobileNetV3(model_type='large', num_classes=num_classes)

    if pretrained:
        # 加载 ImageNet 预训练权重
        url = "https://download.pytorch.org/models/mobilenet_v3_large-8738c79e.pth"
        state_dict = load_state_dict_from_url(url, progress=True)
        model.load_state_dict(state_dict)

    return model


# ============== 模型结构打印 ==============

if __name__ == '__main__':
    print("=" * 80)
    print("MobileNetV3-Small 结构")
    print("=" * 80)
    model_small = mobilenet_v3_small(pretrained=False, num_classes=102)
    print(model_small)
    print(f"\n参数量: {sum(p.numel() for p in model_small.parameters()):,}")

    print("\n" + "=" * 80)
    print("MobileNetV3-Large 结构")
    print("=" * 80)
    model_large = mobilenet_v3_large(pretrained=False, num_classes=102)
    print(model_large)
    print(f"\n参数量: {sum(p.numel() for p in model_large.parameters()):,}")

    # 测试前向传播
    x = torch.randn(1, 3, 224, 224)
    print("\n" + "=" * 80)
    print("前向传播测试")
    print("=" * 80)
    print(f"输入: {x.shape}")
    print(f"Small 输出: {model_small(x).shape}")
    print(f"Large 输出: {model_large(x).shape}")
