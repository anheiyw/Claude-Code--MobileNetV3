"""
数据集加载模块
使用 torchvision.datasets 加载 Oxford Flowers 102
"""

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


def get_train_transform(config):
    """获取训练数据增强变换"""
    transform_list = []

    if config.TRAIN_AUGMENT.get('random_resized_crop', True):
        transform_list.append(transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)))

    if config.TRAIN_AUGMENT.get('random_horizontal_flip', True):
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

    if config.TRAIN_AUGMENT.get('random_vertical_flip', False):
        transform_list.append(transforms.RandomVerticalFlip(p=0.5))

    if config.TRAIN_AUGMENT.get('random_rotation', 0) > 0:
        transform_list.append(transforms.RandomRotation(config.TRAIN_AUGMENT['random_rotation']))

    if config.TRAIN_AUGMENT.get('color_jitter', True):
        transform_list.append(transforms.ColorJitter(
            brightness=config.TRAIN_AUGMENT.get('brightness', 0.3),
            contrast=config.TRAIN_AUGMENT.get('contrast', 0.3),
            saturation=config.TRAIN_AUGMENT.get('saturation', 0.3),
            hue=config.TRAIN_AUGMENT.get('hue', 0.1),
        ))

    # 标准化（ImageNet统计量）
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.NORMALIZE_MEAN,
            std=config.NORMALIZE_STD
        )
    ])

    return transforms.Compose(transform_list)


def get_test_transform(config):
    """获取验证/测试数据变换"""
    return transforms.Compose([
        transforms.Resize(config.TEST_AUGMENT.get('resize', 256)),
        transforms.CenterCrop(config.TEST_AUGMENT.get('center_crop', 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.NORMALIZE_MEAN,
            std=config.NORMALIZE_STD
        )
    ])


def get_dataloaders(config):
    """
    获取训练、验证和测试数据加载器

    Args:
        config: 配置对象

    Returns:
        train_loader, val_loader, test_loader
    """
    # 获取数据变换
    train_transform = get_train_transform(config)
    test_transform = get_test_transform(config)

    # 下载标志
    download = config.DOWNLOAD_DATA
    data_root = config.DATA_ROOT

    # 加载 Flowers102 数据集
    # split='train' 使用官方训练集 (1020张)
    train_dataset = torchvision.datasets.Flowers102(
        root=data_root,
        split='train',
        download=download,
        transform=train_transform
    )

    # split='val' 使用官方验证集 (1020张)
    val_dataset = torchvision.datasets.Flowers102(
        root=data_root,
        split='val',
        download=False,
        transform=test_transform
    )

    # split='test' 使用官方测试集 (6149张)
    test_dataset = torchvision.datasets.Flowers102(
        root=data_root,
        split='test',
        download=False,
        transform=test_transform
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE == 'cuda' else False,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE == 'cuda' else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.TEST_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE == 'cuda' else False
    )

    print(f"数据加载完成:")
    print(f"  训练集: {len(train_dataset)} 张")
    print(f"  验证集: {len(val_dataset)} 张")
    print(f"  测试集: {len(test_dataset)} 张")
    print(f"  类别数: {config.NUM_CLASSES}")

    return train_loader, val_loader, test_loader


def get_single_image_transform(config):
    """获取单张图像推理的变换"""
    return get_test_transform(config)
