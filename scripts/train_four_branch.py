"""
四分支对比重建训练脚本
实现老师设计的完整4行对比学习架构：

第一行：原始 vs 平移旋转增广 → 拉近（物理空间接近的动作在隐空间也接近）
第二行：原始 vs 负样本 → 推远（不同人的特征要分开）
第三行：joints特征 vs mesh特征 → 对齐（多模态对齐）
第四行：原始 vs 动作变化增广 → 拉近（动作微小变化在隐空间也接近）

损失函数：
- L_recon: 重建损失（4个分支都要重建）
- L_spatial: 第一行拉近
- L_neg: 第二行推远
- L_modal: 第三行多模态对齐
- L_action: 第四行拉近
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
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from config_fall_detection import cfg
from data.dataset import HDF5Dataset
from data.four_branch_dataset import FourBranchDataset, four_branch_collate_fn
from models.full_model_with_decoder import FallDetectionModel
from losses.four_branch_loss import FourBranchContrastiveLoss


def parse_args():
    parser = argparse.ArgumentParser(description='四分支对比重建训练')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_epochs', type=int, default=None)
    parser.add_argument('--learning_rate', type=float, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--eval_only', action='store_true')
    
    # 损失权重（调整后的默认值）
    parser.add_argument('--recon_weight', type=float, default=1e-7, help='重建损失权重（大幅降低！原始loss约1.6M）')
    parser.add_argument('--spatial_weight', type=float, default=1.0, help='第一行：平移旋转增广拉近')
    parser.add_argument('--neg_weight', type=float, default=1.0, help='第二行：负样本推远')
    parser.add_argument('--modal_weight', type=float, default=0.5, help='第三行：多模态对齐')
    parser.add_argument('--action_weight', type=float, default=1.0, help='第四行：动作变化增广拉近')
    # 分类损失已移除（老师说不用分类器更高级）
    # parser.add_argument('--cls_weight', type=float, default=0.0, help='分类损失权重')
    parser.add_argument('--margin', type=float, default=0.1, help='负样本margin（根据latent std调整，当前约0.04）')
    parser.add_argument('--distance_type', type=str, default='l2', choices=['l1', 'l2', 'cosine'])
    
    # 优化参数
    parser.add_argument('--normalize_features', action='store_true', default=False, help='是否L2归一化特征（调试时关闭）')
    parser.add_argument('--temperature', type=float, default=0.07, help='InfoNCE温度参数（越小对比越难）')
    parser.add_argument('--use_infonce', action='store_true', default=True, help='使用InfoNCE loss（推荐）')
    parser.add_argument('--early_stop', type=int, default=20, help='早停patience（0表示不早停）')
    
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


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, cfg, writer):
    """训练一个epoch（四分支对比学习）"""
    model.train()
    
    epoch_losses = {
        'total': [],
        'total_recon': [],
        'L_spatial': [], 'L_neg': [], 'L_modal': [], 'L_action': [],
        'L_diversity': [], 'L_cls': [],
        'dist_pos': [], 'dist_neg': []
    }
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        # 解包四分支数据
        orig = batch['orig']
        spatial_aug = batch['spatial_aug']
        neg = batch['neg']
        action_aug = batch['action_aug']
        
        # 移到GPU
        joints_orig = orig['joints'].to(device)
        mesh_orig = orig['mesh'].to(device)
        
        joints_spatial = spatial_aug['joints'].to(device)
        mesh_spatial = spatial_aug['mesh'].to(device)
        
        joints_neg = neg['joints'].to(device)
        mesh_neg = neg['mesh'].to(device)
        
        joints_action = action_aug['joints'].to(device)
        mesh_action = action_aug['mesh'].to(device)
        
        # ========== 4次前向传播（同一个模型，共享权重） ==========
        outputs_orig = model(joints_orig, mesh_orig, return_all=True)
        outputs_spatial = model(joints_spatial, mesh_spatial, return_all=True)
        outputs_neg = model(joints_neg, mesh_neg, return_all=True)
        outputs_action = model(joints_action, mesh_action, return_all=True)
        
        # 第二行：负样本的latent特征加detach
        # 老师说：人体姿态编码器输出的特征加detach，让负样本当锚点不动
        # 只对latent加detach，重建损失还是要有梯度的
        outputs_neg['latent'] = outputs_neg['latent'].detach()
        
        # ========== 第三行：多模态对齐 ==========
        # 提取仅关节和仅网格的特征（用于多模态对齐）
        joint_features = None
        mesh_features = None
        
        # 开启多模态对齐：joints特征 vs mesh特征
        if hasattr(model, 'fusion') and hasattr(model.fusion, 'joint_encoder'):
            B, T, _, _ = joints_orig.shape
            joint_feat = model.fusion.joint_encoder(joints_orig)
            mesh_feat = model.fusion.mesh_encoder(mesh_orig)
            # L2归一化
            joint_features = F.normalize(joint_feat.mean(dim=1), p=2, dim=-1)
            mesh_features = F.normalize(mesh_feat.mean(dim=1), p=2, dim=-1)
        
        # ========== 准备GT ==========
        gt_orig = {'joints': joints_orig, 'mesh': mesh_orig}
        gt_neg = {'joints': joints_neg, 'mesh': mesh_neg}
        
        # ========== 准备标签（仅用于评估，不参与训练损失）==========
        labels_orig = orig['label'].to(device)
        labels_neg = neg['label'].to(device)
        
        # ========== 调试：检查latent特征 ==========
        if batch_idx == 0 and epoch == 0:
            print(f"\n[DEBUG] Latent特征检查:")
            print(f"  orig latent: shape={outputs_orig['latent'].shape}, "
                  f"mean={outputs_orig['latent'].mean():.4f}, "
                  f"std={outputs_orig['latent'].std():.4f}, "
                  f"min={outputs_orig['latent'].min():.4f}, "
                  f"max={outputs_orig['latent'].max():.4f}")
            print(f"  spatial latent: mean={outputs_spatial['latent'].mean():.4f}, std={outputs_spatial['latent'].std():.4f}")
            print(f"  neg latent: mean={outputs_neg['latent'].mean():.4f}, std={outputs_neg['latent'].std():.4f}")
            print(f"  action latent: mean={outputs_action['latent'].mean():.4f}, std={outputs_action['latent'].std():.4f}")
            
            # 检查原始距离
            with torch.no_grad():
                diff_spatial = (outputs_orig['latent'] - outputs_spatial['latent']).abs().mean()
                diff_neg = (outputs_orig['latent'] - outputs_neg['latent']).abs().mean()
                diff_action = (outputs_orig['latent'] - outputs_action['latent']).abs().mean()
                print(f"  原始差异: spatial={diff_spatial:.6f}, neg={diff_neg:.6f}, action={diff_action:.6f}")
        
        # ========== 计算损失 ==========
        total_loss, loss_dict = criterion(
            outputs_orig, outputs_spatial, outputs_neg, outputs_action,
            gt_orig, gt_neg,
            joint_features, mesh_features,
            labels_orig, labels_neg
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
            'loss': f"{loss_dict['total']:.2f}",
            'cls': f"{loss_dict.get('L_cls', 0):.4f}",
            'spatial': f"{loss_dict.get('L_spatial', 0):.4f}",
            'neg': f"{loss_dict.get('L_neg', 0):.4f}"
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
            labels = batch['label'].view(-1).to(device)
            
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


def visualize_tsne(model, dataloader, device, cfg, epoch, save_dir):
    """
    t-SNE 可视化隐空间特征
    看同类动作是否聚在一起
    """
    model.eval()
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Extracting features'):
            joints = batch['joints'].to(device)
            mesh = batch['mesh'].to(device)
            labels = batch['label'].view(-1)
            
            outputs = model(joints, mesh, return_all=True)
            features = outputs['latent'].cpu().numpy()
            
            all_features.append(features)
            all_labels.append(labels.numpy())
    
    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # t-SNE 降维
    print(f"  运行 t-SNE (样本数: {len(all_features)})...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_features)-1))
    features_2d = tsne.fit_transform(all_features)
    
    # 绘图
    plt.figure(figsize=(12, 10))
    
    # 动作类别名称
    action_names = cfg.DATASET.ACTION_CLASSES
    
    # 为每个类别画散点
    unique_labels = np.unique(all_labels)
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = all_labels == label
        plt.scatter(
            features_2d[mask, 0], 
            features_2d[mask, 1],
            c=[colors[i]],
            label=action_names[label] if label < len(action_names) else f'Class {label}',
            alpha=0.6,
            s=20
        )
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.title(f't-SNE Visualization (Epoch {epoch+1})')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.tight_layout()
    
    # 保存
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'tsne_epoch_{epoch+1:03d}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  t-SNE 图保存到: {save_path}")
    
    return save_path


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
    cfg.LOSS.RECONSTRUCTION_WEIGHT = args.recon_weight
    cfg.LOSS.SPATIAL_WEIGHT = args.spatial_weight
    cfg.LOSS.NEGATIVE_WEIGHT = args.neg_weight
    cfg.LOSS.MODAL_WEIGHT = args.modal_weight
    cfg.LOSS.ACTION_WEIGHT = args.action_weight
    # 分类损失已移除（老师说不用分类器更高级）
    cfg.LOSS.CLASSIFICATION_WEIGHT = 0.0
    cfg.LOSS.NEGATIVE_MARGIN = args.margin
    cfg.LOSS.DISTANCE_TYPE = args.distance_type
    cfg.LOSS.NORMALIZE_FEATURES = args.normalize_features
    cfg.LOSS.TEMPERATURE = args.temperature
    cfg.LOSS.USE_INFONCE = args.use_infonce
    
    print("=" * 70)
    print("四分支对比重建训练（老师设计的完整架构）")
    print("=" * 70)
    print("\n架构说明：")
    print("  第一行：原始 vs 平移旋转增广 → 拉近（物理空间接近 → 隐空间接近）")
    print("  第二行：原始 vs 负样本 → 推远（不同人的特征分开）")
    print("  第三行：joints特征 vs mesh特征 → 对齐（多模态对齐）")
    print("  第四行：原始 vs 动作变化增广 → 拉近（动作微变化 → 隐空间接近）")
    print("\n损失权重：")
    print(f"  重建损失:     {args.recon_weight}")
    print(f"  L_spatial:    {args.spatial_weight} (第一行)")
    print(f"  L_neg:        {args.neg_weight} (第二行, margin={args.margin})")
    print(f"  L_modal:      {args.modal_weight} (第三行)")
    print(f"  L_action:     {args.action_weight} (第四行)")
    print(f"  L_cls:        0.0 (已移除，老师说不用分类器更高级)")
    print(f"  距离类型:     {args.distance_type}")
    print("=" * 70)
    
    # 设置环境
    device = setup_environment(args, cfg)
    
    # 构建数据加载器
    print("\n构建数据加载器...")
    base_train_dataset = HDF5Dataset(
        feature_dir=cfg.FEATURE_DIR,
        subjects=cfg.DATASET.TRAIN_SUBJECTS,
        seq_length=cfg.DATASET.SEQ_LENGTH,
        stride=cfg.DATASET.STRIDE,
        split='train'
    )
    
    train_dataset = FourBranchDataset(base_train_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY,
        collate_fn=four_branch_collate_fn,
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
    
    print(f"  训练集: {len(train_dataset)} 样本, {len(train_loader)} batches")
    print(f"  测试集: {len(test_loader.dataset)} 样本")
    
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
    criterion = FourBranchContrastiveLoss(cfg)
    
    # TensorBoard
    log_dir = os.path.join(cfg.LOG_DIR, 'four_branch')
    writer = SummaryWriter(log_dir) if cfg.LOG.TENSORBOARD else None
    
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
    best_loss = float('inf')
    patience_counter = 0
    early_stop_patience = args.early_stop
    
    for epoch in range(start_epoch, cfg.TRAIN.NUM_EPOCHS):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{cfg.TRAIN.NUM_EPOCHS}")
        print(f"{'='*70}")
        
        # 训练
        train_losses = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, cfg, writer
        )
        
        print(f"\n训练损失:")
        print(f"  总损失:       {train_losses['total']:.6f}")
        recon_raw = train_losses.get('total_recon', 0)
        recon_weighted = recon_raw * args.recon_weight
        print(f"  重建损失:     {recon_raw:.2f} × {args.recon_weight} = {recon_weighted:.6f}")
        print(f"  L_spatial:    {train_losses.get('L_spatial', 0):.6f} (第一行-拉近)")
        print(f"  L_neg:        {train_losses.get('L_neg', 0):.6f} (第二行-推远)")
        print(f"  L_modal:      {train_losses.get('L_modal', 0):.6f} (第三行-对齐)")
        print(f"  L_action:     {train_losses.get('L_action', 0):.6f} (第四行-拉近)")
        print(f"  L_diversity:  {train_losses.get('L_diversity', 0):.6f} (多样性)")
        print(f"  L_cls:        {train_losses.get('L_cls', 0):.6f} (分类损失)")
        
        # 显示距离信息（判断对比学习是否有效）
        dist_pos = train_losses.get('dist_pos', 0)
        dist_neg = train_losses.get('dist_neg', 0)
        if dist_neg > 0:
            print(f"  距离: pos={dist_pos:.4f}, neg={dist_neg:.4f}, 差={dist_neg-dist_pos:.4f}")
            if dist_neg > dist_pos:
                print(f"  ✓ 对比学习有效！负样本距离 > 正样本距离")
            else:
                print(f"  ✗ 警告：负样本距离 <= 正样本距离，对比学习可能无效")
        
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
                patience_counter = 0
                save_checkpoint(model, optimizer, scheduler, epoch, cfg, 
                              'checkpoint_four_branch_best.pth')
                print(f"  ✓ 最佳模型已保存! (准确率: {best_accuracy:.2%})")
            else:
                patience_counter += 1
                print(f"  准确率未提升 ({patience_counter}/{early_stop_patience})")
        
        # t-SNE 可视化（每10个epoch）
        if (epoch + 1) % 10 == 0:
            tsne_dir = os.path.join(cfg.RESULT_DIR, 'tsne')
            visualize_tsne(model, test_loader, device, cfg, epoch, tsne_dir)
            
            # 早停检查
            if early_stop_patience > 0 and patience_counter >= early_stop_patience:
                print(f"\n早停触发！连续 {early_stop_patience} 次评估未提升")
                break
        
        # 定期保存
        if (epoch + 1) % cfg.LOG.SAVE_FREQ == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, cfg,
                          f'checkpoint_four_branch_epoch_{epoch+1:03d}.pth')
        
        # 更新学习率
        scheduler.step()
        print(f"  学习率: {optimizer.param_groups[0]['lr']:.6f}")
    
    # 最终评估
    print("\n" + "="*70)
    print("训练完成！")
    print("="*70)
    
    final_results = evaluate(model, test_loader, device, cfg)
    print(f"最终准确率: {final_results['accuracy']:.2%}")
    print(f"最佳准确率: {best_accuracy:.2%}")
    
    if writer:
        writer.close()
    
    print("\n✓ 四分支对比学习训练完成!")


if __name__ == '__main__':
    main()
