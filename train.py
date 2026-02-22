"""
MobileNetV3 训练脚本
基于 torchvision 官方实现，用于 Oxford Flowers 102 分类
"""

import os
import sys
import argparse
import time
import copy
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config as cfg
from utils import get_dataloaders, AverageMeter, accuracy, MetricsTracker, plot_training_history


def set_seed(seed):
    """设置随机种子以保证可复现性"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_model(model_type='small', num_classes=102, pretrained=True, dropout_rate=0.2):
    """
    创建 MobileNetV3 模型（使用 torchvision 官方实现）

    Args:
        model_type: 'small' 或 'large'
        num_classes: 分类类别数
        pretrained: 是否使用 ImageNet 预训练权重
        dropout_rate: Dropout 比例

    Returns:
        model: MobileNetV3 模型
    """
    import torchvision.models as models

    if model_type == 'small':
        model = models.mobilenet_v3_small(pretrained=pretrained)
    elif model_type == 'large':
        model = models.mobilenet_v3_large(pretrained=pretrained)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    # 修改分类头以适配 Flowers102
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    # 添加 Dropout（如果需要）
    if dropout_rate > 0:
        model.classifier = nn.Sequential(
            nn.Linear(model.classifier[0].in_features, model.classifier[0].out_features),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(model.classifier[0].out_features, num_classes)
        )

    return model


def get_optimizer(model, config):
    """创建优化器"""
    if config.OPTIMIZER == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
    elif config.OPTIMIZER == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
    elif config.OPTIMIZER == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.LEARNING_RATE,
            momentum=config.MOMENTUM,
            weight_decay=config.WEIGHT_DECAY
        )
    else:
        raise ValueError(f"不支持的优化器类型: {config.OPTIMIZER}")

    return optimizer


def get_scheduler(optimizer, config):
    """创建学习率调度器"""
    if config.LR_SCHEDULER == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config.T_MAX,
            eta_min=config.MIN_LR
        )
    elif config.LR_SCHEDULER == 'step':
        scheduler = StepLR(
            optimizer,
            step_size=config.STEP_SIZE,
            gamma=config.GAMMA
        )
    elif config.LR_SCHEDULER == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True
        )
    else:
        scheduler = None

    return scheduler


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, config, writer=None):
    """训练一个 epoch"""
    model.train()

    losses = AverageMeter()
    accs = AverageMeter()

    # 创建进度条
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{config.EPOCHS} [Train]')

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 计算准确率
        acc = accuracy(outputs, labels, topk=(1,))[0]

        # 更新统计
        losses.update(loss.item(), images.size(0))
        accs.update(acc, images.size(0))

        # 更新进度条
        pbar.set_postfix({
            'Loss': f'{losses.avg:.4f}',
            'Acc': f'{accs.avg:.2f}%'
        })

        # 记录到 TensorBoard
        if writer is not None and batch_idx % config.PRINT_FREQ == 0:
            global_step = epoch * len(train_loader) + batch_idx
            writer.add_scalar('Train/BatchLoss', loss.item(), global_step)
            writer.add_scalar('Train/BatchAcc', acc, global_step)

    return losses.avg, accs.avg


def validate(model, val_loader, criterion, device, epoch, config, writer=None):
    """验证模型"""
    model.eval()

    losses = AverageMeter()
    accs = AverageMeter()

    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Epoch {epoch}/{config.EPOCHS} [Val]  ')

        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 计算准确率
            acc = accuracy(outputs, labels, topk=(1,))[0]

            # 更新统计
            losses.update(loss.item(), images.size(0))
            accs.update(acc, images.size(0))

            # 更新进度条
            pbar.set_postfix({
                'Loss': f'{losses.avg:.4f}',
                'Acc': f'{accs.avg:.2f}%'
            })

    # 记录到 TensorBoard
    if writer is not None:
        writer.add_scalar('Val/Loss', losses.avg, epoch)
        writer.add_scalar('Val/Accuracy', accs.avg, epoch)

    return losses.avg, accs.avg


def save_checkpoint(model, optimizer, scheduler, epoch, acc, config, is_best=False, filename='checkpoint.pth'):
    """保存模型检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'accuracy': acc,
        'config': {
            'model_type': config.MODEL_TYPE,
            'num_classes': config.NUM_CLASSES,
        }
    }

    filepath = os.path.join(config.CHECKPOINT_DIR, filename)
    torch.save(checkpoint, filepath)

    if is_best:
        print(f"[Best] 模型已保存: {filepath}")


def load_checkpoint(model, checkpoint_path, optimizer=None, scheduler=None):
    """加载模型检查点"""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    start_epoch = checkpoint.get('epoch', 0) + 1
    best_acc = checkpoint.get('accuracy', 0.0)

    print(f"检查点已加载: {checkpoint_path}")
    print(f"  从 Epoch {start_epoch} 继续训练")
    print(f"  历史最佳准确率: {best_acc:.2f}%")

    return start_epoch, best_acc


def main(args):
    # 解析命令行参数覆盖配置
    if args.model:
        cfg.MODEL_TYPE = args.model
    if args.epochs:
        cfg.EPOCHS = args.epochs
    if args.batch_size:
        cfg.BATCH_SIZE = args.batch_size
    if args.lr:
        cfg.LEARNING_RATE = args.lr
    if args.pretrained is not None:
        cfg.USE_PRETRAINED = args.pretrained

    # 设置随机种子
    set_seed(cfg.SEED)

    # 创建必要的目录
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # 设置设备
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"MobileNetV3-{cfg.MODEL_TYPE.upper()} Training on Flowers102")
    print(f"{'='*60}")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Model: MobileNetV3-{cfg.MODEL_TYPE.upper()}")
    print(f"Pretrained: {cfg.USE_PRETRAINED}")
    print(f"{'='*60}\n")

    # 加载数据
    print("Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(cfg)

    # 创建模型
    print("Creating model...")
    model = get_model(
        model_type=cfg.MODEL_TYPE,
        num_classes=cfg.NUM_CLASSES,
        pretrained=cfg.USE_PRETRAINED,
        dropout_rate=cfg.DROPOUT_RATE
    )
    model = model.to(device)

    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")

    # 损失函数
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)

    # 优化器
    optimizer = get_optimizer(model, cfg)

    # 学习率调度器
    scheduler = get_scheduler(optimizer, cfg)

    # TensorBoard
    writer = None
    if cfg.TENSORBOARD:
        writer = SummaryWriter(log_dir=cfg.LOG_DIR)

    # 指标追踪
    metrics_tracker = MetricsTracker()

    # 恢复训练
    start_epoch = 1
    best_acc = 0.0
    patience_counter = 0

    if args.checkpoint:
        start_epoch, best_acc = load_checkpoint(model, args.checkpoint, optimizer, scheduler)

    # 训练循环
    print(f"\n{'='*60}")
    print(f"Starting training from Epoch {start_epoch} to {cfg.EPOCHS}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        print(f"\nEpoch [{epoch}/{cfg.EPOCHS}]")
        print("-" * 60)

        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch, cfg, writer)

        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch, cfg, writer)

        # 记录指标
        metrics_tracker.update_train(train_loss, train_acc)
        metrics_tracker.update_val(val_loss, val_acc)
        if scheduler is not None:
            current_lr = optimizer.param_groups[0]['lr']
            metrics_tracker.update_lr(current_lr)

        # 学习率调度
        if cfg.LR_SCHEDULER == 'plateau':
            scheduler.step(val_acc)
        elif scheduler is not None:
            scheduler.step()

        # 记录学习率到 TensorBoard
        if writer is not None:
            writer.add_scalar('Train/LearningRate', optimizer.param_groups[0]['lr'], epoch)

        # 保存检查点
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1

        # 定期保存检查点（每 SAVE_FREQ 个 epoch）
        if epoch % cfg.SAVE_FREQ == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, val_acc, cfg,
                          is_best=is_best, filename=f'epoch_{epoch}.pth')

        # 单独保存最佳模型（不创建额外的 epoch_X.pth 文件）
        if is_best:
            save_checkpoint(model, optimizer, scheduler, epoch, val_acc, cfg,
                          is_best=True, filename='best_model.pth')

        # 打印摘要
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"  Best Acc:   {best_acc:.2f}%")
        print(f"  LR:         {optimizer.param_groups[0]['lr']:.6f}")

        # 早停
        if cfg.EARLY_STOPPING and patience_counter >= cfg.PATIENCE:
            print(f"\n早停触发: 验证准确率已 {cfg.PATIENCE} 轮未提升")
            break

    # 绘制训练历史
    plot_training_history(metrics_tracker, save_path='results/training_history.png')

    # 保存最终模型
    print(f"\n{'='*60}")
    print(f"Training completed!")
    print(f"Best validation accuracy: {best_acc:.2f}%")
    print(f"{'='*60}\n")

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    import shutil

    parser = argparse.ArgumentParser(description='MobileNetV3 Training on Flowers102')

    parser.add_argument('--model', type=str, choices=['small', 'large'],
                       help='Model type (small/large)')
    parser.add_argument('--epochs', type=int,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float,
                       help='Learning rate')
    parser.add_argument('--pretrained', action='store_true', default=None,
                       help='Use pretrained weights')
    parser.add_argument('--no-pretrained', dest='pretrained', action='store_false',
                       help='Do not use pretrained weights')
    parser.add_argument('--checkpoint', type=str,
                       help='Path to checkpoint for resuming training')

    args = parser.parse_args()

    main(args)
