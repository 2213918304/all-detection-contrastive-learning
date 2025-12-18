"""
动作分类器模块
将隐空间表示映射到动作类别
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActionClassifier(nn.Module):
    """
    动作分类器
    输入: (B, latent_dim) -> 输出: (B, num_classes)
    """
    
    def __init__(self, latent_dim=128, num_classes=15, dropout=0.5, use_bn=False):
        super().__init__()
        
        layers = []
        
        # 可选的中间层
        if use_bn:
            layers.extend([
                nn.Linear(latent_dim, latent_dim),
                nn.BatchNorm1d(latent_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
        
        # 分类层
        layers.append(nn.Linear(latent_dim if not use_bn else latent_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
        self.num_classes = num_classes
    
    def forward(self, x):
        """
        Args:
            x: (B, latent_dim) 隐空间表示
        Returns:
            logits: (B, num_classes) 未归一化的分数
            probs: (B, num_classes) 概率分布
        """
        logits = self.classifier(x)  # (B, num_classes)
        probs = F.softmax(logits, dim=-1)  # (B, num_classes)
        
        return logits, probs
    
    def predict(self, x):
        """
        预测类别
        
        Args:
            x: (B, latent_dim)
        Returns:
            predictions: (B,) 预测的类别索引
            confidence: (B,) 预测的置信度
        """
        logits, probs = self.forward(x)
        
        confidence, predictions = torch.max(probs, dim=-1)  # (B,), (B,)
        
        return predictions, confidence


class ActionClassifierWithUncertainty(nn.Module):
    """
    带不确定性估计的分类器
    使用Monte Carlo Dropout估计预测不确定性
    """
    
    def __init__(self, latent_dim=128, num_classes=15, dropout=0.5):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        self.num_classes = num_classes
        self.dropout = dropout
    
    def forward(self, x, num_samples=1):
        """
        Args:
            x: (B, latent_dim)
            num_samples: MC采样次数（推理时>1）
        Returns:
            logits: (B, num_classes)
            uncertainty: (B, num_classes) 不确定性（标准差）
        """
        if num_samples == 1:
            # 训练时或快速推理
            logits = self.classifier(x)
            return logits, None
        
        # MC Dropout推理
        self.train()  # 启用dropout
        
        logits_samples = []
        for _ in range(num_samples):
            logits = self.classifier(x)
            logits_samples.append(logits)
        
        logits_samples = torch.stack(logits_samples, dim=0)  # (num_samples, B, num_classes)
        
        # 计算均值和标准差
        mean_logits = logits_samples.mean(dim=0)  # (B, num_classes)
        std_logits = logits_samples.std(dim=0)    # (B, num_classes)
        
        self.eval()  # 恢复eval模式
        
        return mean_logits, std_logits


class MultiHeadClassifier(nn.Module):
    """
    多头分类器
    同时预测粗粒度和细粒度的动作类别
    """
    
    def __init__(self, latent_dim=128, num_coarse_classes=5, num_fine_classes=15, dropout=0.5):
        super().__init__()
        
        # 共享特征提取
        self.shared = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # 粗粒度分类头
        self.coarse_head = nn.Linear(256, num_coarse_classes)
        
        # 细粒度分类头
        self.fine_head = nn.Linear(256, num_fine_classes)
        
        self.num_coarse_classes = num_coarse_classes
        self.num_fine_classes = num_fine_classes
    
    def forward(self, x):
        """
        Args:
            x: (B, latent_dim)
        Returns:
            coarse_logits: (B, num_coarse_classes)
            fine_logits: (B, num_fine_classes)
        """
        shared_feat = self.shared(x)  # (B, 256)
        
        coarse_logits = self.coarse_head(shared_feat)  # (B, num_coarse_classes)
        fine_logits = self.fine_head(shared_feat)      # (B, num_fine_classes)
        
        return coarse_logits, fine_logits


if __name__ == "__main__":
    print("测试分类器模块...")
    print("=" * 60)
    
    # 测试基础分类器
    print("1. 测试 ActionClassifier...")
    classifier = ActionClassifier(latent_dim=128, num_classes=15)
    
    x = torch.randn(4, 128)  # (B, 128)
    logits, probs = classifier(x)
    
    print(f"输入 shape: {x.shape}")
    print(f"logits shape: {logits.shape}")
    print(f"probs shape: {probs.shape}")
    print(f"probs 求和: {probs.sum(dim=-1)}")  # 应该都是1.0
    print(f"第一个样本的概率分布前5个: {probs[0, :5]}")
    
    # 测试预测
    print("\n2. 测试预测功能...")
    predictions, confidence = classifier.predict(x)
    print(f"预测类别: {predictions}")
    print(f"预测置信度: {confidence}")
    
    # 测试带不确定性的分类器
    print("\n3. 测试 ActionClassifierWithUncertainty...")
    unc_classifier = ActionClassifierWithUncertainty(latent_dim=128, num_classes=15)
    
    # 训练模式（单次采样）
    unc_classifier.train()
    logits, uncertainty = unc_classifier(x, num_samples=1)
    print(f"训练模式 - logits shape: {logits.shape}")
    print(f"训练模式 - uncertainty: {uncertainty}")
    
    # 推理模式（MC Dropout）
    unc_classifier.eval()
    mean_logits, std_logits = unc_classifier(x, num_samples=10)
    print(f"推理模式 - mean_logits shape: {mean_logits.shape}")
    print(f"推理模式 - std_logits shape: {std_logits.shape}")
    print(f"第一个样本的不确定性: {std_logits[0, :5]}")
    
    # 测试多头分类器
    print("\n4. 测试 MultiHeadClassifier...")
    multi_classifier = MultiHeadClassifier(
        latent_dim=128,
        num_coarse_classes=5,
        num_fine_classes=15
    )
    
    coarse_logits, fine_logits = multi_classifier(x)
    print(f"粗粒度 logits shape: {coarse_logits.shape}")
    print(f"细粒度 logits shape: {fine_logits.shape}")
    
    # 测试梯度流
    print("\n5. 测试梯度流...")
    loss = logits.sum()
    loss.backward()
    
    has_grad = any(p.grad is not None for p in classifier.parameters())
    print(f"梯度是否正常: {has_grad}")
    
    # 测试模型参数量
    print("\n6. 模型参数统计...")
    total_params = sum(p.numel() for p in classifier.parameters())
    trainable_params = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
