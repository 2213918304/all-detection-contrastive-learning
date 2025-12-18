"""
对比重建训练脚本
实现老师要求的5个Loss架构：

流程：
1. 原始样本 → 模型 → 特征1, 坐标1
2. 平移旋转增广 → 模型 → 特征2, 坐标2
3. Batch中另一个人 → 模型 → 特征3, 坐标3

5个Loss：
- L1: 坐标1与GT的重建损失
- L2: 坐标2与GT的重建损失
- L3: 坐标3与GT3的重建损失
- L4: 特征1与特征2的距离（正样本，拉近）
- L5: 特征1与特征3的距离（负样本，推远）
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
import time
from tqdm import tqdm
import numpy as np

from config_fall_detection import cfg
from data.dataset import HDF5Dataset
from data.contrastive_dataset import ContrastiveDataset, create_contrastive_dataloader
from models.full_model_with_decoder import FallDetectionModel
from losses.contrastive_recon_loss import ContrastiveReconstructionLoss


def parse_args():
    parser = argparse.ArgumentParser(description='对比重建训练')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_epochs', type=int, default=None)
    parser.add_argument('--learning_rate', type=float, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--eval_only', action='store_true')
    
    # 新增参数（调整后的默认值）
    parser.add_argument('--positive_weight', type=float, default=1.0, help='L4正样本损失权重')
    parser.add_argument('--negative_weight', type=float, default=1.0, help='L5负样本损失权重')
    parser.add_argument('--margin', type=float, default=2.0, help='负样本margin（增大让负样本推得更远）')
    parser.add_argument('--distance_type', type=str, default='l2', choices=['l1', 'l2'])
    parser.add_argument('--recon_weight', type=float, default=1e-5, help='重建损失权重')
    
    return parser.parse_args()


def setup_environment(args, cfg):
    """设置训练环境"""
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    torch.manual_seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.SEED)
    
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    
    return device


def build_triplet_dataloader(cfg, mode='train'):
    """
    构建三元组数据加载器
    返回：(原始, 增广, 负样本)
    """
    print(f"\n构建{mode}数据加载器...")
    
    base_dataset = HDF5Dataset(
        feature_dir=cfg.FEATURE_DIR,
        subjects=cfg.DATASET.TRAIN_SUBJECTS if mode == 'train' else cfg.DATASET.TEST_SUBJECTS,
        seq_length=cfg.DATASET.SEQ_LENGTH,
        stride=cfg.DATASET.STRIDE,
        split=mode
    )
    
    print(f"  基础数据集: {len(base_dataset)} 个样本")
    
    if mode == 'train':
        # 使用对比学习数据集（包含增广）
        dataset = TripletDataset(base_dataset)
        dataloader = DataLoader(
            dataset,
            batch_size=cfg.TRAIN.BATCH_SIZE,
            shuffle=True,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            drop_last=True  # 确保batch完整
        )
    else:
        dataloader = DataLoader(
            base_dataset,
            batch_size=cfg.TEST.BATCH_SIZE,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY
        )
    
    print(f"  Batch数量: {len(dataloader)}")
    return dataloader


class TripletDataset(torch.utils.data.Dataset):
    """
    三元组数据集
    返回：(原始样本, 增广样本, 负样本)
    """
    
    def __init__(self, base_dataset, augmentation_strength=0.1):
        self.base_dataset = base_dataset
        self.aug_strength = augmentation_strength
        
    def __len__(self):
        return len(self.base_dataset)
    
    def augment(self, joints, mesh):
        """
        平移旋转增广
        """
        # 随机平移
        translation = torch.randn(1, 1, 3) * self.aug_strength
        joints_aug = joints + translation
        mesh_aug = mesh + translation
        
        # 随机旋转（绕Y轴）
        angle = torch.randn(1) * 0.1  # 小角度旋转
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        rotation = torch.tensor([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ]).float()
        
        # 应用旋转
        T = joints.shape[0]
        joints_aug = torch.einsum('tvc,cd->tvd', joints_aug, rotation)
        mesh_aug = torch.einsum('tvc,cd->tvd', mesh_aug, rotation)
        
        return joints_aug, mesh_aug
    
    def __getitem__(self, idx):
        # 获取原始样本（HDF5Dataset返回dict）
        sample_orig = self.base_dataset[idx]
        joints_orig = sample_orig['joints']
        mesh_orig = sample_orig['mesh']
        label_orig = sample_orig['label'].item()  # 从tensor转为int
        
        # 增广样本（平移旋转）
        joints_aug, mesh_aug = self.augment(joints_orig.clone(), mesh_orig.clone())
        
        # 负样本（batch中的另一个人）
        neg_idx = (idx + np.random.randint(1, len(self.base_dataset))) % len(self.base_dataset)
        sample_neg = self.base_dataset[neg_idx]
        joints_neg = sample_neg['joints']
        mesh_neg = sample_neg['mesh']
        label_neg = sample_neg['label'].item()
        
        return {
            'orig': (joints_orig, mesh_orig, label_orig),
            'aug': (joints_aug, mesh_aug, label_orig),  # 增广样本标签和原始一样
            'neg': (joints_neg, mesh_neg, label_neg)
        }


def triplet_collate_fn(batch):
    """三元组数据的collate函数"""
    joints_orig = torch.stack([item['orig'][0] for item in batch])
    mesh_orig = torch.stack([item['orig'][1] for item in batch])
    labels_orig = torch.tensor([item['orig'][2] for item in batch])
    
    joints_aug = torch.stack([item['aug'][0] for item in batch])
    mesh_aug = torch.stack([item['aug'][1] for item in batch])
    
    joints_neg = torch.stack([item['neg'][0] for item in batch])
    mesh_neg = torch.stack([item['neg'][1] for item in batch])
    labels_neg = torch.tensor([item['neg'][2] for item in batch])
    
    return {
        'orig': (joints_orig, mesh_orig, labels_orig),
        'aug': (joints_aug, mesh_aug, labels_orig),
        'neg': (joints_neg, mesh_neg, labels_neg)
    }


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg, writer):
    """训练一个epoch（5个Loss）"""
    model.train()
    
    epoch_losses = {
        'total': [], 
        'L1_recon_orig': [], 'L2_recon_aug': [], 'L3_recon_neg': [], 
        'L4_positive': [], 'L5_negative': []
    }
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        # 解包数据
        joints_orig, mesh_orig, labels_orig = batch['orig']
        joints_aug, mesh_aug, _ = batch['aug']
        joints_neg, mesh_neg, labels_neg = batch['neg']
        
        # 移到GPU
        joints_orig = joints_orig.to(device)
        mesh_orig = mesh_orig.to(device)
        joints_aug = joints_aug.to(device)
        mesh_aug = mesh_aug.to(device)
        joints_neg = joints_neg.to(device)
        mesh_neg = mesh_neg.to(device)
        
        # ========== 3次前向传播（同一个模型） ==========
        # 输入1：原始样本
        outputs_orig = model(joints_orig, mesh_orig, return_all=True)
        
        # 输入2：增广样本
        outputs_aug = model(joints_aug, mesh_aug, return_all=True)
        
        # 输入3：负样本（batch中另一个人）
        outputs_neg = model(joints_neg, mesh_neg, return_all=True)
        
        # ========== 准备GT ==========
        gt_orig = {'joints': joints_orig, 'mesh': mesh_orig}
        gt_aug = {'joints': joints_orig, 'mesh': mesh_orig}  # 增广的GT和原始一样
        gt_neg = {'joints': joints_neg, 'mesh': mesh_neg}
        
        # ========== 计算5个Loss ==========
        total_loss, loss_dict = criterion(
            outputs_orig, outputs_aug, outputs_neg,
            gt_orig, gt_aug, gt_neg
        )
        
        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        
        # 梯度裁剪
        if cfg.TRAIN.GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP)
        
        optimizer.step()
        
        # 记录损失
        for key in epoch_losses:
            if key in loss_dict:
                epoch_losses[key].append(loss_dict[key])
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f"{loss_dict['total']:.4f}",
            'L4': f"{loss_dict.get('L4_positive', loss_dict.get('L4', 0)):.4f}",
            'L5': f"{loss_dict.get('L5_negative', loss_dict.get('L5', 0)):.4f}"
        })
        
        # TensorBoard
        if writer is not None and batch_idx % cfg.LOG.PRINT_FREQ == 0:
            global_step = epoch * len(dataloader) + batch_idx
            for key, value in loss_dict.items():
                writer.add_scalar(f'train/{key}', value, global_step)
    
    # epoch平均损失
    avg_losses = {key: np.mean(values) if values else 0 
                  for key, values in epoch_losses.items()}
    
    return avg_losses


def evaluate(model, dataloader, device, cfg):
    """评估模型"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_recon_errors = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            joints = batch['joints'].to(device)
            mesh = batch['mesh'].to(device)
            labels = batch['label'].view(-1).to(device)  # 确保是1维
            
            outputs = model(joints, mesh, return_all=True)
            
            # 预测
            preds = torch.argmax(outputs['logits'], dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            
            # 重建误差
            recon_error = F.mse_loss(
                outputs['reconstructed']['joints'], joints
            ).item()
            all_recon_errors.append(recon_error)
    
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    
    accuracy = (all_preds == all_labels).float().mean().item()
    avg_recon_error = np.mean(all_recon_errors)
    
    return {
        'accuracy': accuracy,
        'recon_error': avg_recon_error
    }


def save_checkpoint(model, optimizer, scheduler, epoch, cfg, filename):
    """保存checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None
    }
    filepath = os.path.join(cfg.CHECKPOINT_DIR, filename)
    torch.save(checkpoint, filepath)
    print(f"  Checkpoint保存到: {filepath}")


def main():
    args = parse_args()
    
    # 更新配置
    if args.batch_size:
        cfg.TRAIN.BATCH_SIZE = args.batch_size
    if args.num_epochs:
        cfg.TRAIN.NUM_EPOCHS = args.num_epochs
    if args.learning_rate:
        cfg.TRAIN.LEARNING_RATE = args.learning_rate
    
    # 更新损失权重
    cfg.LOSS.POSITIVE_WEIGHT = args.positive_weight
    cfg.LOSS.NEGATIVE_WEIGHT = args.negative_weight
    cfg.LOSS.NEGATIVE_MARGIN = args.margin
    cfg.LOSS.RECONSTRUCTION_WEIGHT = args.recon_weight
    cfg.LOSS.DISTANCE_TYPE = args.distance_type
    
    print("=" * 60)
    print("对比重建训练（5个Loss）")
    print("=" * 60)
    print("\n架构：")
    print("  输入1(原始) → 模型 → 特征1, 坐标1")
    print("  输入2(增广) → 模型 → 特征2, 坐标2")
    print("  输入3(负样本) → 模型 → 特征3, 坐标3")
    print("\n5个Loss：")
    print(f"  L1: 坐标1重建损失 (权重: {cfg.LOSS.RECONSTRUCTION_WEIGHT})")
    print(f"  L2: 坐标2重建损失 (权重: {cfg.LOSS.RECONSTRUCTION_WEIGHT})")
    print(f"  L3: 坐标3重建损失 (权重: {cfg.LOSS.RECONSTRUCTION_WEIGHT})")
    print(f"  L4: 正样本对齐 (权重: {args.positive_weight})")
    print(f"  L5: 负样本推远 (权重: {args.negative_weight}, margin: {args.margin})")
    print("=" * 60)
    
    # 设置环境
    device = setup_environment(args, cfg)
    
    # 构建数据加载器
    train_dataset = TripletDataset(
        HDF5Dataset(
            feature_dir=cfg.FEATURE_DIR,
            subjects=cfg.DATASET.TRAIN_SUBJECTS,
            seq_length=cfg.DATASET.SEQ_LENGTH,
            stride=cfg.DATASET.STRIDE,
            split='train'
        )
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY,
        collate_fn=triplet_collate_fn,
        drop_last=True
    )
    
    test_loader = DataLoader(
        HDF5Dataset(
            feature_dir=cfg.FEATURE_DIR,
            subjects=cfg.DATASET.TEST_SUBJECTS,
            seq_length=cfg.DATASET.SEQ_LENGTH,
            stride=cfg.DATASET.STRIDE,
            split='test'
        ),
        batch_size=cfg.TEST.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY
    )
    
    print(f"\n训练集: {len(train_dataset)} 样本, {len(train_loader)} batches")
    print(f"测试集: {len(test_loader.dataset)} 样本")
    
    # 构建模型
    print("\n构建模型...")
    model = FallDetectionModel(cfg)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params:,}")
    
    # 构建优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.TRAIN.LEARNING_RATE,
        weight_decay=cfg.TRAIN.WEIGHT_DECAY
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.TRAIN.NUM_EPOCHS,
        eta_min=1e-6
    )
    
    # 构建损失函数
    criterion = ContrastiveReconstructionLoss(cfg)
    
    # TensorBoard
    writer = SummaryWriter(cfg.LOG_DIR) if cfg.LOG.TENSORBOARD else None
    
    # 恢复训练
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"\n从epoch {start_epoch}恢复训练")
    
    # 只评估
    if args.eval_only:
        results = evaluate(model, test_loader, device, cfg)
        print(f"\n准确率: {results['accuracy']:.2%}")
        print(f"重建误差: {results['recon_error']:.6f}")
        return
    
    # 训练循环
    print("\n开始训练...")
    best_accuracy = 0.0
    
    for epoch in range(start_epoch, cfg.TRAIN.NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{cfg.TRAIN.NUM_EPOCHS}")
        print(f"{'='*60}")
        
        # 训练
        train_losses = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, cfg, writer
        )
        
        print(f"\n训练损失:")
        print(f"  总损失: {train_losses['total']:.4f}")
        print(f"  L1(原始重建): {train_losses.get('L1_recon_orig', 0):.4f}")
        print(f"  L2(增广重建): {train_losses.get('L2_recon_aug', 0):.4f}")
        print(f"  L3(负样本重建): {train_losses.get('L3_recon_neg', 0):.4f}")
        print(f"  L4(正样本对齐): {train_losses.get('L4_positive', 0):.4f}")
        print(f"  L5(负样本推远): {train_losses.get('L5_negative', 0):.4f}")
        
        # 评估
        if (epoch + 1) % 5 == 0:
            results = evaluate(model, test_loader, device, cfg)
            print(f"\n评估:")
            print(f"  准确率: {results['accuracy']:.2%}")
            print(f"  重建误差: {results['recon_error']:.6f}")
            
            if writer:
                writer.add_scalar('test/accuracy', results['accuracy'], epoch)
                writer.add_scalar('test/recon_error', results['recon_error'], epoch)
            
            if results['accuracy'] > best_accuracy:
                best_accuracy = results['accuracy']
                save_checkpoint(model, optimizer, scheduler, epoch, cfg, 
                              'checkpoint_best.pth')
                print(f"  ✓ 最佳模型已保存! (准确率: {best_accuracy:.2%})")
        
        # 定期保存
        if (epoch + 1) % cfg.LOG.SAVE_FREQ == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, cfg,
                          f'checkpoint_epoch_{epoch+1:03d}.pth')
        
        # 更新学习率
        scheduler.step()
        print(f"  学习率: {optimizer.param_groups[0]['lr']:.6f}")
    
    # 最终评估
    print("\n" + "="*60)
    print("训练完成！")
    print("="*60)
    
    final_results = evaluate(model, test_loader, device, cfg)
    print(f"最终准确率: {final_results['accuracy']:.2%}")
    print(f"最佳准确率: {best_accuracy:.2%}")
    
    if writer:
        writer.close()
    
    print("\n✓ 训练完成!")


if __name__ == '__main__':
    main()
