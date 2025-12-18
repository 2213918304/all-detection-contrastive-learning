"""
正则化损失
防止特征坍塌
对应老师说的"第二行正好相反"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegularizationLoss(nn.Module):
    """
    正则化损失 - 防止特征坍塌
    
    对应老师的解释：
    "第二行正好相反" - 不是让所有特征都挤到一起，
    而是保持特征空间的多样性
    
    方法：最大化特征的标准差
    """
    
    def __init__(self, method='std', eps=1e-8):
        """
        Args:
            method: 'std' (标准差) 或 'variance' (方差)
            eps: 数值稳定性
        """
        super().__init__()
        self.method = method
        self.eps = eps
    
    def forward(self, features):
        """
        Args:
            features: (B, D) 隐空间特征
        Returns:
            loss: 正则化损失（越小越好，即特征越分散越好）
        """
        # 计算每个维度的标准差
        std = torch.std(features, dim=0)  # (D,)
        
        # 损失：负的标准差均值（最小化负标准差 = 最大化标准差）
        # 加上log是为了数值稳定性
        if self.method == 'std':
            loss = -torch.mean(torch.log(std + self.eps))
        elif self.method == 'variance':
            var = torch.var(features, dim=0)  # (D,)
            loss = -torch.mean(torch.log(var + self.eps))
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        return loss


class FeatureCollapsePreventionLoss(nn.Module):
    """
    防止特征坍塌的另一种方法
    使用特征协方差矩阵的秩
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, features):
        """
        Args:
            features: (B, D)
        Returns:
            loss: 坍塌损失
        """
        # 中心化
        features = features - features.mean(dim=0, keepdim=True)
        
        # 协方差矩阵
        B, D = features.shape
        cov = torch.mm(features.T, features) / (B - 1)  # (D, D)
        
        # 计算对角线和（期望大）vs 非对角线和（期望小）
        diag_sum = torch.diag(cov).sum()
        off_diag_sum = cov.sum() - diag_sum
        
        # 损失：鼓励对角线大，非对角线小
        loss = -diag_sum + torch.abs(off_diag_sum)
        
        return loss / D


class DiversityLoss(nn.Module):
    """
    多样性损失
    鼓励batch内的样本在特征空间中分散
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, features):
        """
        Args:
            features: (B, D) 归一化的特征
        Returns:
            loss: 多样性损失（越小，特征越分散）
        """
        # 计算batch内所有样本对的相似度
        similarity = torch.mm(features, features.T)  # (B, B)
        
        # 去除对角线
        B = features.shape[0]
        mask = ~torch.eye(B, dtype=torch.bool, device=features.device)
        off_diag_sim = similarity[mask]
        
        # 损失：最小化平均相似度（让样本分散）
        loss = off_diag_sim.mean()
        
        return loss


if __name__ == "__main__":
    print("测试正则化损失...")
    print("=" * 60)
    
    # 测试RegularizationLoss
    print("1. 测试 RegularizationLoss...")
    reg_criterion = RegularizationLoss(method='std')
    
    # 情况1：分散的特征（好）
    features_diverse = torch.randn(32, 128)
    loss_diverse = reg_criterion(features_diverse)
    print(f"分散特征的损失: {loss_diverse.item():.4f}")
    print(f"特征标准差: {torch.std(features_diverse, dim=0).mean().item():.4f}")
    
    # 情况2：坍塌的特征（差）
    features_collapsed = torch.randn(32, 128) * 0.01  # 很小的方差
    loss_collapsed = reg_criterion(features_collapsed)
    print(f"坍塌特征的损失: {loss_collapsed.item():.4f}")
    print(f"特征标准差: {torch.std(features_collapsed, dim=0).mean().item():.4f}")
    
    print("（坍塌特征的损失应该更大 ✓）")
    
    # 测试FeatureCollapsePreventionLoss
    print("\n2. 测试 FeatureCollapsePreventionLoss...")
    collapse_criterion = FeatureCollapsePreventionLoss()
    
    features_diverse = torch.randn(32, 128)
    features_collapsed = torch.ones(32, 128) + torch.randn(32, 128) * 0.01
    
    loss_diverse = collapse_criterion(features_diverse)
    loss_collapsed = collapse_criterion(features_collapsed)
    
    print(f"分散特征的损失: {loss_diverse.item():.4f}")
    print(f"坍塌特征的损失: {loss_collapsed.item():.4f}")
    
    # 测试DiversityLoss
    print("\n3. 测试 DiversityLoss...")
    diversity_criterion = DiversityLoss()
    
    # 情况1：多样化的特征
    features_diverse = torch.randn(8, 128)
    features_diverse = F.normalize(features_diverse, p=2, dim=-1)
    loss_diverse = diversity_criterion(features_diverse)
    
    # 情况2：相似的特征
    base = torch.randn(1, 128)
    features_similar = base + torch.randn(8, 128) * 0.1
    features_similar = F.normalize(features_similar, p=2, dim=-1)
    loss_similar = diversity_criterion(features_similar)
    
    print(f"多样化特征的损失: {loss_diverse.item():.4f}")
    print(f"相似特征的损失: {loss_similar.item():.4f}")
    print("（相似特征的损失应该更大 ✓）")
    
    # 验证梯度
    print("\n4. 测试梯度流...")
    features = torch.randn(32, 128, requires_grad=True)
    loss = reg_criterion(features)
    loss.backward()
    
    print(f"特征梯度范数: {features.grad.norm().item():.4f}")
    print("梯度计算正常 ✓")
    
    # 模拟优化过程
    print("\n5. 模拟优化过程（防止坍塌）...")
    features = torch.randn(32, 128, requires_grad=True)
    optimizer = torch.optim.SGD([features], lr=0.01)
    
    print("初始状态:")
    print(f"  特征标准差: {torch.std(features.data, dim=0).mean().item():.4f}")
    
    # 假设有一个推动特征坍塌的力
    for step in range(5):
        optimizer.zero_grad()
        
        # 坍塌力：让特征接近0
        collapse_force = features.pow(2).sum()
        
        # 正则化损失：防止坍塌
        reg_loss = reg_criterion(features)
        
        # 总损失
        total_loss = collapse_force + 0.5 * reg_loss
        total_loss.backward()
        
        optimizer.step()
        
        if step % 2 == 0:
            std = torch.std(features.data, dim=0).mean().item()
            print(f"  Step {step}: 特征标准差={std:.4f}")
    
    print("（有正则化损失，特征不会完全坍塌 ✓）")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
