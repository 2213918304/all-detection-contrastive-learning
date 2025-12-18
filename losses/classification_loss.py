"""
分类损失
标准的交叉熵损失 + 标签平滑
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    """
    分类损失（交叉熵）
    支持标签平滑
    """
    
    def __init__(self, num_classes=15, label_smoothing=0.1, weight=None):
        """
        Args:
            num_classes: 类别数
            label_smoothing: 标签平滑系数 (0-1)
            weight: 类别权重 (处理类别不平衡)
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        self.weight = weight
        
        if label_smoothing > 0:
            self.criterion = nn.CrossEntropyLoss(
                weight=weight,
                label_smoothing=label_smoothing
            )
        else:
            self.criterion = nn.CrossEntropyLoss(weight=weight)
    
    def forward(self, logits, labels):
        """
        Args:
            logits: (B, num_classes) 未归一化的分数
            labels: (B,) 真实标签
        Returns:
            loss: 标量
        """
        loss = self.criterion(logits, labels)
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss - 处理类别不平衡
    论文: Focal Loss for Dense Object Detection
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: 平衡因子
            gamma: 聚焦参数（gamma越大，对难分样本关注越多）
            reduction: 'mean', 'sum', 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, logits, labels):
        """
        Args:
            logits: (B, num_classes)
            labels: (B,)
        Returns:
            loss: 标量
        """
        # 计算交叉熵
        ce_loss = F.cross_entropy(logits, labels, reduction='none')  # (B,)
        
        # 计算概率
        probs = F.softmax(logits, dim=-1)  # (B, num_classes)
        pt = probs[torch.arange(len(labels)), labels]  # (B,) 正确类别的概率
        
        # Focal weight
        focal_weight = (1 - pt) ** self.gamma
        
        # Alpha weight
        alpha_weight = self.alpha
        
        # Focal Loss
        loss = alpha_weight * focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


if __name__ == "__main__":
    print("测试分类损失...")
    print("=" * 60)
    
    # 测试标准分类损失
    print("1. 测试 ClassificationLoss...")
    criterion = ClassificationLoss(num_classes=15, label_smoothing=0.1)
    
    logits = torch.randn(4, 15)  # (B, 15)
    labels = torch.tensor([0, 2, 5, 14])  # (B,)
    
    loss = criterion(logits, labels)
    print(f"输入 logits shape: {logits.shape}")
    print(f"输入 labels shape: {labels.shape}")
    print(f"损失值: {loss.item():.4f}")
    
    # 测试梯度
    loss.backward()
    print("梯度计算正常 ✓")
    
    # 测试Focal Loss
    print("\n2. 测试 FocalLoss...")
    focal_criterion = FocalLoss(alpha=0.25, gamma=2.0)
    
    logits = torch.randn(4, 15)
    labels = torch.tensor([0, 2, 5, 14])
    
    focal_loss = focal_criterion(logits, labels)
    print(f"Focal Loss: {focal_loss.item():.4f}")
    
    # 测试类别权重
    print("\n3. 测试类别权重...")
    # 模拟类别不平衡：类别0很少出现
    class_weights = torch.ones(15)
    class_weights[0] = 5.0  # 给稀有类别更高权重
    
    weighted_criterion = ClassificationLoss(num_classes=15, weight=class_weights)
    
    # 两个batch，一个包含稀有类别，一个不包含
    logits1 = torch.randn(2, 15)
    labels1 = torch.tensor([0, 1])  # 包含稀有类别0
    
    logits2 = torch.randn(2, 15)
    labels2 = torch.tensor([1, 2])  # 不包含稀有类别
    
    loss1 = weighted_criterion(logits1, labels1)
    loss2 = weighted_criterion(logits2, labels2)
    
    print(f"包含稀有类别的损失: {loss1.item():.4f}")
    print(f"不包含稀有类别的损失: {loss2.item():.4f}")
    
    # 对比不同难度样本的Focal Loss
    print("\n4. 对比Focal Loss对易/难样本的关注...")
    focal_criterion = FocalLoss(alpha=1.0, gamma=2.0, reduction='none')
    
    # 易样本（高置信度）
    easy_logits = torch.tensor([[10.0, 0.0, 0.0]])  # 很确定是类别0
    easy_label = torch.tensor([0])
    
    # 难样本（低置信度）
    hard_logits = torch.tensor([[1.0, 0.9, 0.8]])  # 不太确定
    hard_label = torch.tensor([0])
    
    easy_loss = focal_criterion(easy_logits, easy_label)
    hard_loss = focal_criterion(hard_logits, hard_label)
    
    print(f"易样本损失: {easy_loss.item():.4f}")
    print(f"难样本损失: {hard_loss.item():.4f}")
    print("（Focal Loss对难样本的损失更大 ✓）")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
