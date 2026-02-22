"""
可视化工具模块
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from .flower_names import get_flower_name


def denormalize(tensor, mean, std):
    """反标准化图像张量"""
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return tensor * std + mean


def visualize_predictions(model, device, dataloader, config, num_samples=10, save_path='results/predictions.png'):
    """
    可视化模型预测结果

    Args:
        model: 训练好的模型
        device: 运行设备
        dataloader: 数据加载器
        config: 配置对象
        num_samples: 可视化样本数量
        save_path: 保存路径
    """
    model.eval()
    images_shown = 0

    # 创建子图
    cols = 5
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            # 模型预测
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            probs = torch.softmax(outputs, dim=1)

            for i in range(images.size(0)):
                if images_shown >= num_samples:
                    break

                # 反标准化图像
                img = denormalize(images[i].cpu(), config.NORMALIZE_MEAN, config.NORMALIZE_STD)
                img = torch.clamp(img, 0, 1)
                img = img.permute(1, 2, 0).numpy()

                # 获取预测概率
                prob, topk_idx = torch.topk(probs[i], 3)
                prob = prob.cpu().numpy()
                topk_idx = topk_idx.cpu().numpy()

                # 显示图像
                axes[images_shown].imshow(img)

                # 构建标题
                true_name = get_flower_name(labels[i].item())
                pred_name = get_flower_name(preds[i].item())
                title_color = 'green' if labels[i] == preds[i] else 'red'

                title = f"True: {true_name}\nPred: {pred_name} ({probs[i, preds[i]]*100:.1f}%)\n"
                title += f"Top-3: {[f'{get_flower_name(idx)}({p*100:.1f}%)' for idx, p in zip(topk_idx, prob)]}"

                axes[images_shown].set_title(title, fontsize=8, color=title_color)
                axes[images_shown].axis('off')

                images_shown += 1

            if images_shown >= num_samples:
                break

    # 隐藏多余的子图
    for i in range(images_shown, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"预测结果已保存到: {save_path}")
    plt.close()


def plot_training_history(metrics_tracker, save_path='results/training_history.png'):
    """
    绘制训练历史曲线

    Args:
        metrics_tracker: 指标追踪器
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(metrics_tracker.train_loss) + 1)

    # 损失曲线
    axes[0].plot(epochs, metrics_tracker.train_loss, 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, metrics_tracker.val_loss, 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 准确率曲线
    axes[1].plot(epochs, metrics_tracker.train_acc, 'b-', label='Train Acc', linewidth=2)
    axes[1].plot(epochs, metrics_tracker.val_acc, 'r-', label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 学习率曲线
    if metrics_tracker.learning_rates:
        axes[2].plot(epochs, metrics_tracker.learning_rates, 'g-', linewidth=2)
        axes[2].set_xlabel('Epoch', fontsize=12)
        axes[2].set_ylabel('Learning Rate', fontsize=12)
        axes[2].set_title('Learning Rate Schedule', fontsize=14)
        axes[2].set_yscale('log')
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, 'No learning rate data', ha='center', va='center')
        axes[2].set_xticks([])
        axes[2].set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练历史曲线已保存到: {save_path}")
    plt.close()


def plot_confusion_matrix(cm, class_names=None, save_path='results/confusion_matrix.png', figsize=(12, 10)):
    """
    绘制混淆矩阵

    Args:
        cm: 混淆矩阵
        class_names: 类别名称列表
        save_path: 保存路径
        figsize: 图像大小
    """
    plt.figure(figsize=figsize)

    # 计算每个类别的准确率
    class_acc = cm.diagonal() / cm.sum(axis=1)

    # 显示前30个类别的混淆矩阵（避免过于拥挤）
    n_classes = min(30, len(cm))
    cm_subset = cm[:n_classes, :n_classes]

    plt.imshow(cm_subset, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (First 30 Classes)', fontsize=14)
    plt.colorbar(label='Count')

    if class_names:
        tick_marks = np.arange(n_classes)
        plt.xticks(tick_marks, [class_names[i] for i in tick_marks], rotation=90, fontsize=8)
        plt.yticks(tick_marks, [class_names[i] for i in tick_marks], fontsize=8)

    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"混淆矩阵已保存到: {save_path}")
    plt.close()
