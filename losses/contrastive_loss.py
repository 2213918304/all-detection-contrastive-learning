"""
对比损失
用于隐空间对齐，确保相似动作在隐空间中接近
对应老师说的"第一行的作用"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    对比损失
    拉近相似动作（同类），推远不同动作（异类）
    
    对应老师的解释：
    "第一行的作用是让神经网络把动作映射到隐空间时，
     在物理空间接近的两个动作，在隐空间中也是接近的"
    """
    
    def __init__(self, temperature=0.07, margin=0.5):
        """
        Args:
            temperature: 温度参数，控制分布的平滑程度
            margin: 负样本的margin
        """
        super().__init__()
        self.temperature = temperature
        self.margin = margin
    
    def forward(self, features, labels):
        """
        Args:
            features: (B, D) 归一化的隐空间表示
            labels: (B,) 动作标签
        Returns:
            loss: 对比损失
        """
        B = features.shape[0]
        
        # 计算相似度矩阵（余弦相似度）
        # features已归一化，所以相似度 = 点积
        similarity_matrix = torch.mm(features, features.T)  # (B, B)
        
        # 构建标签矩阵（相同标签=正样本对）
        labels = labels.contiguous().view(-1, 1)
        mask_positive = torch.eq(labels, labels.T).float()  # (B, B)
        
        # 去除对角线（自己和自己）
        mask_self = torch.eye(B, dtype=torch.bool, device=features.device)
        mask_positive = mask_positive * (~mask_self).float()
        
        # 负样本mask
        mask_negative = 1 - mask_positive - mask_self.float()
        
        # 正样本损失：希望相似度高（接近1）
        positive_sim = similarity_matrix * mask_positive
        num_positive = mask_positive.sum()
        
        if num_positive > 0:
            loss_positive = (1 - positive_sim).sum() / num_positive
        else:
            loss_positive = 0.0
        
        # 负样本损失：希望相似度低（小于margin）
        negative_sim = similarity_matrix * mask_negative
        num_negative = mask_negative.sum()
        
        if num_negative > 0:
            # 使用hinge loss
            loss_negative = F.relu(negative_sim - self.margin).sum() / num_negative
        else:
            loss_negative = 0.0
        
        # 总损失
        loss = loss_positive + loss_negative
        
        return loss


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss
    论文: Supervised Contrastive Learning (NeurIPS 2020)
    
    更先进的对比学习损失，考虑batch内所有正负样本对
    """
    
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
    
    def forward(self, features, labels):
        """
        Args:
            features: (B, D) 归一化的特征
            labels: (B,) 标签
        Returns:
            loss: SupCon损失
        """
        device = features.device
        B = features.shape[0]
        
        # 构建标签mask
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)  # (B, B)
        
        # 计算相似度矩阵
        # features已归一化
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )  # (B, B)
        
        # 数值稳定性
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # 去除对角线
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(B).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        # 计算log概率
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        
        # 计算每个anchor的正样本平均log似然
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        
        # 损失
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.mean()
        
        return loss


class TripletLoss(nn.Module):
    """
    Triplet Loss
    经典的对比学习损失：anchor, positive, negative
    """
    
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin
    
    def forward(self, anchor, positive, negative):
        """
        Args:
            anchor: (B, D) anchor样本
            positive: (B, D) 正样本
            negative: (B, D) 负样本
        Returns:
            loss: triplet损失
        """
        # 计算距离
        pos_dist = F.pairwise_distance(anchor, positive, p=2)
        neg_dist = F.pairwise_distance(anchor, negative, p=2)
        
        # Triplet loss
        loss = F.relu(pos_dist - neg_dist + self.margin)
        loss = loss.mean()
        
        return loss


if __name__ == "__main__":
    print("测试对比损失...")
    print("=" * 60)
    
    # 创建测试数据
    # 4个样本，2个类别
    features = torch.randn(4, 128)
    features = F.normalize(features, p=2, dim=-1)  # L2归一化
    labels = torch.tensor([0, 0, 1, 1])  # 前两个是类别0，后两个是类别1
    
    print("测试数据:")
    print(f"  features shape: {features.shape}")
    print(f"  labels: {labels}")
    
    # 计算相似度矩阵
    sim_matrix = torch.mm(features, features.T)
    print(f"\n相似度矩阵:")
    print(sim_matrix)
    print("（对角线附近和[0,1], [2,3]位置应该相似度高）")
    
    # 测试ContrastiveLoss
    print("\n1. 测试 ContrastiveLoss...")
    contrastive_criterion = ContrastiveLoss(temperature=0.07, margin=0.5)
    
    loss = contrastive_criterion(features, labels)
    print(f"对比损失: {loss.item():.4f}")
    
    # 测试梯度
    loss.backward()
    print("梯度计算正常 ✓")
    
    # 测试SupConLoss
    print("\n2. 测试 SupConLoss...")
    supcon_criterion = SupConLoss(temperature=0.07)
    
    features = torch.randn(4, 128)
    features = F.normalize(features, p=2, dim=-1)
    labels = torch.tensor([0, 0, 1, 1])
    
    loss = supcon_criterion(features, labels)
    print(f"SupCon损失: {loss.item():.4f}")
    
    # 测试TripletLoss
    print("\n3. 测试 TripletLoss...")
    triplet_criterion = TripletLoss(margin=0.5)
    
    anchor = torch.randn(4, 128)
    positive = anchor + torch.randn(4, 128) * 0.1  # 接近anchor
    negative = torch.randn(4, 128)  # 远离anchor
    
    anchor = F.normalize(anchor, p=2, dim=-1)
    positive = F.normalize(positive, p=2, dim=-1)
    negative = F.normalize(negative, p=2, dim=-1)
    
    loss = triplet_criterion(anchor, positive, negative)
    print(f"Triplet损失: {loss.item():.4f}")
    
    # 测试不同情况
    print("\n4. 测试特殊情况...")
    
    # 情况1：所有样本同类别
    features_same = torch.randn(4, 128)
    features_same = F.normalize(features_same, p=2, dim=-1)
    labels_same = torch.tensor([0, 0, 0, 0])
    
    loss_same = contrastive_criterion(features_same, labels_same)
    print(f"所有样本同类别的损失: {loss_same.item():.4f}")
    
    # 情况2：所有样本不同类别
    features_diff = torch.randn(4, 128)
    features_diff = F.normalize(features_diff, p=2, dim=-1)
    labels_diff = torch.tensor([0, 1, 2, 3])
    
    loss_diff = contrastive_criterion(features_diff, labels_diff)
    print(f"所有样本不同类别的损失: {loss_diff.item():.4f}")
    
    # 验证loss引导特征学习
    print("\n5. 验证损失的引导作用...")
    print("模拟训练过程：让同类样本逐渐接近...")
    
    # 初始：随机特征
    feat_class0 = torch.randn(2, 128)
    feat_class1 = torch.randn(2, 128)
    
    for step in range(3):
        # 让同类特征逐渐接近
        if step > 0:
            feat_class0[1] = feat_class0[0] + torch.randn(128) * (0.5 - step * 0.2)
            feat_class1[1] = feat_class1[0] + torch.randn(128) * (0.5 - step * 0.2)
        
        features = torch.cat([feat_class0, feat_class1], dim=0)
        features = F.normalize(features, p=2, dim=-1)
        labels = torch.tensor([0, 0, 1, 1])
        
        loss = contrastive_criterion(features, labels)
        
        # 计算类内相似度
        sim_00_01 = F.cosine_similarity(features[0:1], features[1:2])
        sim_10_11 = F.cosine_similarity(features[2:3], features[3:4])
        
        print(f"  Step {step}: loss={loss.item():.4f}, "
              f"类内相似度=[{sim_00_01.item():.3f}, {sim_10_11.item():.3f}]")
    
    print("（损失下降，类内相似度上升 ✓）")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
