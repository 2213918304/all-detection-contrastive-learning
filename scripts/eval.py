"""
评估脚本
计算准确率、混淆矩阵、特征可视化
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import defaultdict

from config_fall_detection import cfg
from models.full_model_with_decoder import FallDetectionModel
from data.dataset import ActionRecognitionDataset as HDF5Dataset


# 动作类别名称
ACTION_NAMES = [
    'Directions', 'Discussion', 'Eating', 'Greeting', 'Phoning',
    'Posing', 'Purchases', 'Sitting', 'SittingDown', 'Smoking',
    'Photo', 'Waiting', 'Walking', 'WalkDog', 'WalkTogether'
]


def evaluate_classification(model, dataloader, device):
    """评估分类性能"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_latents = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='评估中'):
            joints = batch['joints'].to(device)
            mesh = batch['mesh'].to(device)
            labels = batch['label'].squeeze()
            
            outputs = model(joints, mesh, return_all=True)
            
            probs = torch.softmax(outputs['logits'], dim=-1)
            _, preds = probs.max(dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_latents.append(outputs['latent'].cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_latents = np.vstack(all_latents)
    
    return all_preds, all_labels, all_latents


def compute_metrics(preds, labels, num_classes=15):
    """计算各种指标"""
    # 总体准确率
    accuracy = (preds == labels).mean() * 100
    
    # 每类准确率
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    
    for pred, label in zip(preds, labels):
        class_total[label] += 1
        if pred == label:
            class_correct[label] += 1
    
    class_accuracy = {}
    for c in range(num_classes):
        if class_total[c] > 0:
            class_accuracy[c] = class_correct[c] / class_total[c] * 100
        else:
            class_accuracy[c] = 0
    
    # 混淆矩阵
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for pred, label in zip(preds, labels):
        confusion[label, pred] += 1
    
    return {
        'accuracy': accuracy,
        'class_accuracy': class_accuracy,
        'confusion_matrix': confusion
    }


def print_results(metrics):
    """打印评估结果"""
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    
    print(f"\n总体准确率: {metrics['accuracy']:.2f}%")
    
    print("\n各类准确率:")
    print("-" * 40)
    for c, acc in metrics['class_accuracy'].items():
        if c < len(ACTION_NAMES):
            name = ACTION_NAMES[c]
            print(f"  {name:15s}: {acc:6.2f}%")
    
    print("\n混淆矩阵 (行=真实, 列=预测):")
    print("-" * 60)
    
    # 简化显示（只显示前10个类）
    n = min(10, len(ACTION_NAMES))
    cm = metrics['confusion_matrix'][:n, :n]
    
    header = "      " + " ".join([f"{ACTION_NAMES[i][:4]:>4}" for i in range(n)])
    print(header)
    
    for i in range(n):
        row = " ".join([f"{cm[i,j]:4d}" for j in range(n)])
        print(f"{ACTION_NAMES[i][:4]:>4}  {row}")


def evaluate_feature_quality(latents, labels):
    """评估特征质量（类内/类间距离）"""
    print("\n" + "=" * 60)
    print("特征质量分析")
    print("=" * 60)
    
    # 归一化特征
    latents_norm = latents / np.linalg.norm(latents, axis=1, keepdims=True)
    
    # 计算类内和类间余弦相似度
    unique_labels = np.unique(labels)
    
    intra_similarities = []
    inter_similarities = []
    
    for label in unique_labels:
        mask = labels == label
        class_latents = latents_norm[mask]
        
        if len(class_latents) < 2:
            continue
        
        # 类内相似度
        for i in range(len(class_latents)):
            for j in range(i+1, len(class_latents)):
                sim = np.dot(class_latents[i], class_latents[j])
                intra_similarities.append(sim)
        
        # 类间相似度（与其他类）
        other_mask = labels != label
        other_latents = latents_norm[other_mask]
        
        for cl in class_latents[:10]:  # 采样
            for ol in other_latents[:10]:
                sim = np.dot(cl, ol)
                inter_similarities.append(sim)
    
    intra_mean = np.mean(intra_similarities) if intra_similarities else 0
    inter_mean = np.mean(inter_similarities) if inter_similarities else 0
    
    print(f"\n类内平均相似度: {intra_mean:.4f}")
    print(f"类间平均相似度: {inter_mean:.4f}")
    print(f"差异 (越大越好): {intra_mean - inter_mean:.4f}")
    
    return intra_mean, inter_mean


def main():
    parser = argparse.ArgumentParser(description='模型评估')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型路径')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--save_features', type=str, default=None, help='保存特征到文件')
    args = parser.parse_args()
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 加载数据
    test_dataset = HDF5Dataset(
        feature_dir=cfg.FEATURE_DIR,
        subjects=cfg.DATASET.TEST_SUBJECTS,
        seq_length=cfg.DATASET.SEQ_LENGTH,
        stride=cfg.DATASET.STRIDE,
        split='test'
    )
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    print(f"测试集: {len(test_dataset)} 样本")
    
    # 加载模型
    print(f"\n加载模型: {args.checkpoint}")
    model = FallDetectionModel(cfg).to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ 模型加载成功")
    
    if 'epoch' in checkpoint:
        print(f"  训练轮次: {checkpoint['epoch']}")
    
    # 评估
    preds, labels, latents = evaluate_classification(model, test_loader, device)
    
    # 计算指标
    metrics = compute_metrics(preds, labels)
    print_results(metrics)
    
    # 评估特征质量
    evaluate_feature_quality(latents, labels)
    
    # 保存特征
    if args.save_features:
        np.savez(args.save_features, 
                 latents=latents, 
                 labels=labels, 
                 preds=preds)
        print(f"\n特征已保存到: {args.save_features}")
    
    print("\n" + "=" * 60)
    print("评估完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
