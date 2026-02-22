"""
评估指标计算模块
"""

import torch
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


class AverageMeter:
    """计算和存储平均值和当前值"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """
    计算Top-K准确率

    Args:
        output: 模型输出 (logits)
        target: 真实标签
        topk: 需要计算的Top-K准确率列表，如 (1, 5)

    Returns:
        各Top-K准确率列表
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def calculate_metrics(outputs, targets, num_classes=102):
    """
    计算分类评估指标

    Args:
        outputs: 模型输出预测
        targets: 真实标签
        num_classes: 类别数量

    Returns:
        包含各项指标的字典
    """
    # 获取预测结果
    _, preds = torch.max(outputs, 1)

    # 转换为numpy数组
    preds_np = preds.cpu().numpy()
    targets_np = targets.cpu().numpy()

    # 计算各项指标
    precision = precision_score(targets_np, preds_np, average='macro', zero_division=0)
    recall = recall_score(targets_np, preds_np, average='macro', zero_division=0)
    f1 = f1_score(targets_np, preds_np, average='macro', zero_division=0)

    # 计算混淆矩阵
    cm = confusion_matrix(targets_np, preds_np)

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }


class MetricsTracker:
    """指标追踪器，用于训练过程中记录各项指标"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.train_loss = []
        self.train_acc = []
        self.val_loss = []
        self.val_acc = []
        self.learning_rates = []

    def update_train(self, loss, acc):
        self.train_loss.append(loss)
        self.train_acc.append(acc)

    def update_val(self, loss, acc):
        self.val_loss.append(loss)
        self.val_acc.append(acc)

    def update_lr(self, lr):
        self.learning_rates.append(lr)

    def get_best_epoch(self):
        """获取验证准确率最高的epoch"""
        if not self.val_acc:
            return 0
        return np.argmax(self.val_acc)

    def get_best_acc(self):
        """获取最高验证准确率"""
        if not self.val_acc:
            return 0.0
        return max(self.val_acc)
