# MobileNetV3 与 NAS (Neural Architecture Search)

## NAS 在 MobileNetV3 中的作用

### 1. NAS 搜索阶段

MobileNetV3 的设计分为两个阶段：

#### 阶段1: NAS 搜索 (平台感知的 Neural Architecture Search)

```
┌─────────────────────────────────────────────────────────────────────┐
│                      NAS 搜索流程                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  搜索空间定义                                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ 可选组件:                                                    │    │
│  │ - 卷积核: 3×3, 5×5, 7×7                                     │    │
│  │ - 激活函数: ReLU, ReLU6, HardSwish                          │    │
│  │ - SE模块: 有/无                                             │    │
│  │ - 扩展比例: 3, 4, 6                                         │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                          │                                          │
│                          ▼                                          │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  控制器 (RNN)                                                │    │
│  │  - 采样候选架构                                             │    │
│  │  - 更新策略 (强化学习)                                       │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                          │                                          │
│                          ▼                                          │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  子网络训练 (在代理任务上)                                    │    │
│  │  - 快速评估准确率                                           │    │
│  │  - 测量推理延迟 (在真实手机上)                               │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                          │                                          │
│                          ▼                                          │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  多目标优化                                                  │    │
│  │  最小化: 延迟 + 参数量                                      │    │
│  │  最大化: 准确率                                             │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                          │                                          │
│                          ▼                                          │
│                    搜索到的架构                                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

#### 搜索结果示例

原始论文中的 NAS 搜索发现：

| 层 | NAS 搜索结果 | 人工调整后 | 说明 |
|----|-------------|-----------|------|
| 早期层 | 3×3, ReLU6 | 3×3, ReLU6 | 保持不变 |
| 中期层 | 5×5, ReLU6 | 5×5, HardSwish | 激活函数调整 |
| 后期层 | 3×3/5×5, SE | 3×3/5×5, SE | 添加SE模块 |
| 倒数第二层 | Exp=6 | Exp=6 | 调整扩展比例 |
| 最后一层 | Exp=6 | 无exp | 移除扩展层 |

### 2. 人工调整阶段 (Ad-hoc Adjustments)

NAS 搜索后，作者进行了以下人工优化：

```
┌─────────────────────────────────────────────────────────────────────┐
│                    人工调整项                                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. 激活函数优化                                                     │
│     ┌─────────────────────────────────────────────────────────┐     │
│     │  发现: HardSwish 在深层网络表现更好                        │     │
│     │  动作: 替换部分 ReLU6 为 HardSwish                        │     │
│     └─────────────────────────────────────────────────────────┘     │
│                                                                     │
│  2. SE 模块重定位                                                   │
│     ┌─────────────────────────────────────────────────────────┐     │
│     │  发现: SE 在瓶颈层更有效                                   │     │
│     │  动作: 调整 SE 模块位置                                    │     │
│     └─────────────────────────────────────────────────────────┘     │
│                                                                     │
│  3. 最后几层优化                                                     │
│     ┌─────────────────────────────────────────────────────────┐     │
│     │  移除最后的扩展层                                         │     │
│     │  使用 HardSwish 激活                                       │     │
│     └─────────────────────────────────────────────────────────┘     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 实际使用中的理解

### torchvision 实现的是最终架构

```python
# 这是我提供的 mobilenetv3_model.py
# 它实现的是 NAS + 人工调整后的最终产物

MOBILENET_V3_SMALL_CFG = [
    # 这些配置不是人工指定的，而是 NAS 搜索出来的
    [16, 16, 3, 2, 16, 0.0, 'RE'],   # NAS 结果
    [16, 24, 3, 2, 72, 0.0, 'RE'],   # NAS 结果
    [24, 40, 5, 2, 96, 0.25, 'HS'],  # NAS 搜索到用5×5 + SE
    # ...
]

# 训练时直接使用这个固定架构
model = MobileNetV3(model_type='small')
```

### NAS 本身不是在训练时运行

```
时间线:

─────────────────────────────────────────────────────────────
论文作者 (Google Research)
   │
   │  [耗时数周的 NAS 搜索]
   │
   ▼
得到最终架构配置 (MOBILENET_V3_CFG)
   │
   │  发布论文 + 开源代码
   │
─────────────────────────────────────────────────────────────
你的项目
   │
   │  直接使用最终架构
   │
   ▼
训练 Flowers102 分类器
```

---

## 如果你想实现 NAS

如果你想要自己进行 NAS 搜索，需要额外的框架：

### 简化 NAS 示例概念

```python
"""
这是一个概念性的 NAS 示例，展示搜索思想
实际实现需要完整框架（如 NNI, AutoGluon, Ray Tune）
"""

import random
import torch
import torch.nn as nn


class SearchSpace:
    """定义架构搜索空间"""

    # 可选的卷积核
    KERNELS = [3, 5, 7]

    # 可选的激活函数
    ACTIVATIONS = ['relu', 'relu6', 'hardswish']

    # 可选的扩展比例
    EXPANSION_RATIOS = [3, 4, 6]

    # 是否使用SE模块
    USE_SE = [True, False]


class Individual:
    """一个候选架构"""

    def __init__(self, num_layers=11):
        self.layers = []
        for _ in range(num_layers):
            self.layers.append({
                'kernel': random.choice(SearchSpace.KERNELS),
                'activation': random.choice(SearchSpace.ACTIVATIONS),
                'expansion': random.choice(SearchSpace.EXPANSION_RATIOS),
                'use_se': random.choice(SearchSpace.USE_SE),
            })

    def to_config(self):
        """转换为 MobileNetV3 配置格式"""
        cfg = []
        for layer in self.layers:
            cfg.append([
                0, 0,  # 通道数由其他规则确定
                layer['kernel'],
                1,    # stride
                0,    # exp_channels
                0.25 if layer['use_se'] else 0,  # se_ratio
                'HS' if layer['activation'] == 'hardswish' else 'RE'
            ])
        return cfg

    def fitness(self):
        """
        评估架构质量 (实际NAS中这里要训练子网络)
        返回: (准确率, 延迟) 的加权和
        """
        # 实际 NAS 中需要:
        # 1. 构建这个架构
        # 2. 在代理数据集上训练
        # 3. 在目标设备上测量延迟
        # 4. 返回综合得分

        # 这里只是示例
        acc = random.uniform(0.6, 0.8)
        latency = sum(l['kernel'] for l in self.layers) * 0.001
        return acc / latency  # 简化的适应度函数


def nas_search(population_size=50, generations=100):
    """
    简化的进化算法进行架构搜索

    实际 NAS (如 MNasNet, ProxylessNAS) 使用:
    - 强化学习 (PPO)
    - 进化算法
    - 可微分架构搜索 (DARTS)
    """
    population = [Individual() for _ in range(population_size)]

    for gen in range(generations):
        # 评估当前种群
        scores = [ind.fitness() for ind in population]

        # 选择最优个体
        sorted_pop = [p for _, p in sorted(zip(scores, population), reverse=True)]

        # 交叉变异产生新一代
        new_population = sorted_pop[:population_size//2]  # 精英保留
        while len(new_population) < population_size:
            parent = random.choice(sorted_pop[:10])
            child = mutate(parent)
            new_population.append(child)

        population = new_population
        print(f"Generation {gen}, Best Score: {max(scores):.4f}")

    return population[0].to_config()


def mutate(parent):
    """变异操作"""
    child = Individual()
    for i in range(len(parent.layers)):
        if random.random() < 0.2:  # 20%变异率
            child.layers[i] = parent.layers[i].copy()
            # 随机改变一个属性
            attr = random.choice(['kernel', 'activation', 'expansion', 'use_se'])
            if attr == 'kernel':
                child.layers[i][attr] = random.choice(SearchSpace.KERNELS)
            # ...
        else:
            child.layers[i] = parent.layers[i]
    return child


# 实际使用需要完整框架
# 例如:
# - Facebook NNI: https://github.com/microsoft/nni
# - AutoGluon: https://github.com/awslabs/autogluon
# - Ray Tune: https://docs.ray.io/en/latest/tune/
```

### 实际 NAS 工具

| 工具 | 开发者 | 特点 |
|------|--------|------|
| **NNI** | Microsoft | 支持多种NAS算法 |
| **AutoGluon** | AWS | 自动化机器学习 |
| **Ray Tune** | Ray | 可扩展的超参数搜索 |
| **PyTorch NN** | Meta | 原生NAS支持 |

---

## 总结

| 问题 | 答案 |
|------|------|
| **NAS 在哪里体现？** | NAS 搜索的**结果**体现在配置表 `MOBILENET_V3_CFG` 中 |
| **训练时需要 NAS 吗？** | 不需要。训练直接使用搜索好的固定架构 |
| **如何使用 NAS？** | 需要**额外框架**和**大量计算资源**，耗时数天到数周 |
| **当前代码的作用** | 实现 NAS 搜索到的**最终架构**，用于训练和推理 |

---

## 推荐阅读

1. **MobileNetV3 论文**: "Searching for MobileNetV3"
2. **MNasNet**: "MnasNet: Platform-Aware Neural Architecture Search"
3. **ProxylessNAS**: "ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware"
