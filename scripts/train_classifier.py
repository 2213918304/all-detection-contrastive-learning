"""
分类器微调脚本
冻结编码器，只训练分类头
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from config_fall_detection import cfg
from models.full_model_with_decoder import FallDetectionModel
from data.dataset import ActionRecognitionDataset as HDF5Dataset


def parse_args():
    parser = argparse.ArgumentParser(description='分类器微调')
    parser.add_argument('--checkpoint', type=str, required=True, help='预训练模型路径')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--freeze_encoder', action='store_true', default=True)
    return parser.parse_args()


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='训练')
    for batch in pbar:
        joints = batch['joints'].to(device)
        mesh = batch['mesh'].to(device)
        labels = batch['label'].view(-1).to(device)  # 确保是1维
        
        optimizer.zero_grad()
        
        outputs = model(joints, mesh, return_all=True)
        logits = outputs['logits']
        
        # 处理batch_size=1的情况
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if labels.dim() == 0:
            labels = labels.unsqueeze(0)
        
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return total_loss / len(train_loader), 100. * correct / total


def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='评估'):
            joints = batch['joints'].to(device)
            mesh = batch['mesh'].to(device)
            labels = batch['label'].view(-1).to(device)  # 确保是1维
            
            outputs = model(joints, mesh, return_all=True)
            logits = outputs['logits']
            
            # 处理batch_size=1的情况
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            if labels.dim() == 0:
                labels = labels.unsqueeze(0)
            
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = 100. * correct / total
    return total_loss / len(test_loader), acc, all_preds, all_labels


def main():
    args = parse_args()
    
    print("=" * 60)
    print("分类器微调")
    print("=" * 60)
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 加载数据
    train_dataset = HDF5Dataset(
        feature_dir=cfg.FEATURE_DIR,
        subjects=cfg.DATASET.TRAIN_SUBJECTS,
        seq_length=cfg.DATASET.SEQ_LENGTH,
        stride=cfg.DATASET.STRIDE,
        split='train'
    )
    
    test_dataset = HDF5Dataset(
        feature_dir=cfg.FEATURE_DIR,
        subjects=cfg.DATASET.TEST_SUBJECTS,
        seq_length=cfg.DATASET.SEQ_LENGTH,
        stride=cfg.DATASET.STRIDE,
        split='test'
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"测试集: {len(test_dataset)} 样本")
    
    # 加载模型
    print(f"\n加载预训练模型: {args.checkpoint}")
    model = FallDetectionModel(cfg).to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ 模型加载成功")
    
    # 冻结编码器
    if args.freeze_encoder:
        print("冻结编码器参数...")
        for name, param in model.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
        
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"可训练参数: {trainable:,}")
    
    # 优化器和损失
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    # 训练
    best_acc = 0
    for epoch in range(args.num_epochs):
        print(f"\nEpoch {epoch+1}/{args.num_epochs}")
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device)
        
        scheduler.step()
        
        print(f"训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"测试 - Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%")
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc
            }, 'checkpoints/classifier_best.pth')
            print(f"✓ 保存最佳模型 (Acc: {best_acc:.2f}%)")
    
    print("\n" + "=" * 60)
    print(f"训练完成! 最佳准确率: {best_acc:.2f}%")
    print("=" * 60)


if __name__ == '__main__':
    main()
