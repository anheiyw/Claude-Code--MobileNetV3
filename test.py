"""
MobileNetV3 测试/推理脚本
支持批量测试和单张图像推理
"""

import os
import sys
import argparse
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

import config as cfg
from utils import (
    get_dataloaders,
    accuracy,
    calculate_metrics,
    visualize_predictions,
    plot_confusion_matrix,
    get_flower_name,
    get_flower_names,
    FLOWER_NAMES
)


def get_model(model_type='small', num_classes=102, checkpoint_path=None):
    """
    加载 MobileNetV3 模型

    Args:
        model_type: 'small' 或 'large'
        num_classes: 分类类别数
        checkpoint_path: 检查点文件路径

    Returns:
        model: 加载好权重的模型
    """
    import torchvision.models as models

    # 创建模型
    if model_type == 'small':
        model = models.mobilenet_v3_small(pretrained=False)
    elif model_type == 'large':
        model = models.mobilenet_v3_large(pretrained=False)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    # 修改分类头
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    # 加载检查点
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"模型已加载: {checkpoint_path}")
        if 'epoch' in checkpoint:
            print(f"  检查点来自 Epoch {checkpoint['epoch']}")
        if 'accuracy' in checkpoint:
            print(f"  验证准确率: {checkpoint['accuracy']:.2f}%")
    else:
        print(f"警告: 检查点文件不存在 - {checkpoint_path}")

    return model


def test(model, test_loader, device, config):
    """
    在测试集上评估模型

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 运行设备
        config: 配置对象

    Returns:
        测试结果字典
    """
    model.eval()

    criterion = nn.CrossEntropyLoss()

    all_outputs = []
    all_targets = []
    total_loss = 0.0
    total_samples = 0

    # Top-1 和 Top-5 准确率
    top1_correct = 0
    top5_correct = 0

    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')

        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 统计
            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

            # Top-K 准确率
            _, top5_pred = outputs.topk(5, 1, True, True)
            top1_pred = top5_pred[:, 0]

            top1_correct += (top1_pred == labels).sum().item()
            top5_correct += top5_pred.eq(labels.view(-1, 1).expand_as(top5_pred)).sum().item()

            # 保存用于计算指标
            all_outputs.append(outputs.cpu())
            all_targets.append(labels.cpu())

    # 计算总体指标
    avg_loss = total_loss / total_samples
    top1_acc = 100.0 * top1_correct / total_samples
    top5_acc = 100.0 * top5_correct / total_samples

    # 计算详细指标
    all_outputs = torch.cat(all_outputs, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    metrics = calculate_metrics(all_outputs, all_targets, config.NUM_CLASSES)

    results = {
        'loss': avg_loss,
        'top1_acc': top1_acc,
        'top5_acc': top5_acc,
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1': metrics['f1'],
        'confusion_matrix': metrics['confusion_matrix']
    }

    return results


def predict_single_image(model, image_path, device, config, topk=5):
    """
    对单张图像进行预测

    Args:
        model: 训练好的模型
        image_path: 图像文件路径
        device: 运行设备
        config: 配置对象
        topk: 显示 Top-K 预测结果

    Returns:
        预测结果字典
    """
    model.eval()

    # 加载图像
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"无法加载图像: {e}")
        return None

    # 图像预处理
    from utils.dataset import get_single_image_transform
    transform = get_single_image_transform(config)
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    # 获取 Top-K 预测
    topk_probs, topk_indices = torch.topk(probabilities, min(topk, config.NUM_CLASSES))

    results = []
    for prob, idx in zip(topk_probs.cpu().numpy(), topk_indices.cpu().numpy()):
        results.append({
            'class_id': int(idx),
            'class_name': get_flower_name(int(idx)),
            'probability': float(prob)
        })

    return {
        'image_path': image_path,
        'predictions': results
    }


def print_test_results(results):
    """打印测试结果"""
    print(f"\n{'='*60}")
    print(f"MobileNetV3 Test Evaluation")
    print(f"{'='*60}\n")

    print(f"Test Results:")
    print(f"{'-'*60}")
    print(f"  Loss:          {results['loss']:.4f}")
    print(f"  Top-1 Acc:     {results['top1_acc']:.2f}%")
    print(f"  Top-5 Acc:     {results['top5_acc']:.2f}%")
    print(f"  Precision:     {results['precision']*100:.2f}%")
    print(f"  Recall:        {results['recall']*100:.2f}%")
    print(f"  F1-Score:      {results['f1']*100:.2f}%")
    print(f"{'-'*60}\n")


def print_prediction_results(result):
    """打印单张图像预测结果"""
    print(f"\n{'='*60}")
    print(f"Prediction for: {result['image_path']}")
    print(f"{'='*60}\n")

    print(f"Top-{len(result['predictions'])} Predictions:")
    print(f"{'-'*60}")

    for i, pred in enumerate(result['predictions'], 1):
        print(f"{i}. {pred['class_name']:40s} ({pred['probability']*100:6.2f}%)")

    print(f"{'-'*60}\n")


def main(args):
    # 解析命令行参数覆盖配置
    if args.model:
        cfg.MODEL_TYPE = args.model
    if args.batch_size:
        cfg.TEST_BATCH_SIZE = args.batch_size
    if args.topk:
        cfg.TOPK = args.topk

    # 创建必要的目录
    os.makedirs('results', exist_ok=True)

    # 设置设备
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"MobileNetV3-{cfg.MODEL_TYPE.upper()} Test")
    print(f"{'='*60}")
    print(f"Using device: {device}\n")

    # 加载模型
    model = get_model(
        model_type=cfg.MODEL_TYPE,
        num_classes=cfg.NUM_CLASSES,
        checkpoint_path=args.checkpoint
    )
    model = model.to(device)

    # 单张图像推理
    if args.image:
        result = predict_single_image(model, args.image, device, cfg, topk=cfg.TOPK)
        if result:
            print_prediction_results(result)
        return

    # 批量测试
    if not args.checkpoint:
        print("错误: 批量测试需要指定 --checkpoint 参数")
        return

    # 加载测试数据
    print("Loading test data...")
    _, _, test_loader = get_dataloaders(cfg)

    # 运行测试
    results = test(model, test_loader, device, cfg)
    print_test_results(results)

    # 保存结果到文件
    with open('results/test_results.txt', 'w') as f:
        f.write(f"MobileNetV3-{cfg.MODEL_TYPE.upper()} Test Results\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Loss:          {results['loss']:.4f}\n")
        f.write(f"Top-1 Accuracy: {results['top1_acc']:.2f}%\n")
        f.write(f"Top-5 Accuracy: {results['top5_acc']:.2f}%\n")
        f.write(f"Precision:     {results['precision']*100:.2f}%\n")
        f.write(f"Recall:        {results['recall']*100:.2f}%\n")
        f.write(f"F1-Score:      {results['f1']*100:.2f}%\n")
    print("测试结果已保存到: results/test_results.txt")

    # 可视化预测结果
    if args.visualize:
        print("\n生成可视化结果...")
        visualize_predictions(
            model, device, test_loader, cfg,
            num_samples=cfg.NUM_TEST_SAMPLES,
            save_path='results/predictions.png'
        )

        # 绘制混淆矩阵（只显示部分类别）
        plot_confusion_matrix(
            results['confusion_matrix'],
            class_names=FLOWER_NAMES,
            save_path='results/confusion_matrix.png'
        )

    # 计算每类准确率
    if args.per_class:
        print("\n每类准确率:")
        print(f"{'-'*60}")
        cm = results['confusion_matrix']
        class_acc = cm.diagonal() / cm.sum(axis=1)

        for i, acc in enumerate(class_acc):
            if acc >= 0.9:
                status = "✓"
            elif acc >= 0.7:
                status = "~"
            else:
                status = "✗"
            print(f"  {i:3d}. {get_flower_name(i):40s} {acc*100:5.2f}% {status}")

        print(f"{'-'*60}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MobileNetV3 Testing on Flowers102')

    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (required)')
    parser.add_argument('--image', type=str,
                       help='Path to single image for prediction')
    parser.add_argument('--model', type=str, choices=['small', 'large'],
                       help='Model type (small/large)')
    parser.add_argument('--batch-size', type=int,
                       help='Batch size for testing')
    parser.add_argument('--topk', type=int, default=5,
                       help='Top-K predictions to show')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization plots')
    parser.add_argument('--per-class', action='store_true',
                       help='Show per-class accuracy')

    args = parser.parse_args()

    main(args)
#  python test.py --checkpoint checkpoints/best_model.pth --image C:\Users\Temp\Desktop\MobileNetV3\data\flowers-102\jpg\image_00001.jpg
