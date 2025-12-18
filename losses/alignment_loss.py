"""
多模态对齐损失
确保关节特征和网格特征在语义空间中对齐
"第二行是把不同模态的数据在隐空间中对齐"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiModalAlignmentLoss(nn.Module):
    """
    多模态对齐损失
    让关节特征和网格特征在相同的语义空间中表示相同的动作
    
    对应老师的解释：
    "第二行是把不同模态的数据在隐空间中对齐"
    """
    
    def __init__(self, loss_type='mse'):
        """
        Args:
            loss_type: 'mse', 'cosine', 'kl'
        """
        super().__init__()
        self.loss_type = loss_type
    
    def forward(self, joint_features, mesh_features):
        """
        Args:
            joint_features: (B, T, D) 关节特征
            mesh_features: (B, T, D) 网格特征
        Returns:
            loss: 对齐损失
        """
        if self.loss_type == 'mse':
            # MSE损失
            loss = F.mse_loss(joint_features, mesh_features)
        
        elif self.loss_type == 'cosine':
            # 余弦相似度损失
            # 希望相似度接近1
            cos_sim = F.cosine_similarity(joint_features, mesh_features, dim=-1)  # (B, T)
            loss = (1 - cos_sim).mean()
        
        elif self.loss_type == 'kl':
            # KL散度损失
            # 将特征归一化为概率分布
            joint_prob = F.softmax(joint_features, dim=-1)
            mesh_prob = F.softmax(mesh_features, dim=-1)
            
            loss = F.kl_div(
                joint_prob.log(),
                mesh_prob,
                reduction='batchmean'
            )
        
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")
        
        return loss


class CrossModalContrastiveLoss(nn.Module):
    """
    跨模态对比损失
    更高级的对齐方法，使用对比学习
    """
    
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, joint_features, mesh_features):
        """
        Args:
            joint_features: (B, D) 关节特征（序列级）
            mesh_features: (B, D) 网格特征（序列级）
        Returns:
            loss: 跨模态对比损失
        """
        B = joint_features.shape[0]
        
        # 归一化
        joint_features = F.normalize(joint_features, p=2, dim=-1)
        mesh_features = F.normalize(mesh_features, p=2, dim=-1)
        
        # 计算跨模态相似度
        # 对于相同的样本，关节和网格应该相似（正样本对）
        # 对于不同的样本，应该不相似（负样本对）
        
        # 关节 -> 网格
        logits_j2m = torch.mm(joint_features, mesh_features.T) / self.temperature  # (B, B)
        
        # 标签：对角线为正样本
        labels = torch.arange(B, device=joint_features.device)
        
        # 交叉熵损失（关节预测网格）
        loss_j2m = F.cross_entropy(logits_j2m, labels)
        
        # 网格 -> 关节
        logits_m2j = torch.mm(mesh_features, joint_features.T) / self.temperature
        loss_m2j = F.cross_entropy(logits_m2j, labels)
        
        # 总损失（双向）
        loss = (loss_j2m + loss_m2j) / 2
        
        return loss


class CanonicalCorrelationLoss(nn.Module):
    """
    典型相关分析（CCA）损失
    最大化两个模态之间的相关性
    """
    
    def __init__(self, outdim_size=64, use_all_singular_values=False):
        super().__init__()
        self.outdim_size = outdim_size
        self.use_all_singular_values = use_all_singular_values
    
    def forward(self, H1, H2):
        """
        Args:
            H1: (B, D) 模态1特征
            H2: (B, D) 模态2特征
        Returns:
            loss: CCA损失
        """
        r1 = 1e-3
        r2 = 1e-3
        eps = 1e-9
        
        B = H1.shape[0]
        
        # 中心化
        H1 = H1 - H1.mean(dim=0)
        H2 = H2 - H2.mean(dim=0)
        
        # 协方差矩阵
        SigmaHat12 = (1.0 / (B - 1)) * torch.mm(H1.T, H2)
        SigmaHat11 = (1.0 / (B - 1)) * torch.mm(H1.T, H1) + r1 * torch.eye(H1.shape[1], device=H1.device)
        SigmaHat22 = (1.0 / (B - 1)) * torch.mm(H2.T, H2) + r2 * torch.eye(H2.shape[1], device=H2.device)
        
        # 计算相关性
        # [Sigma11^-0.5 * Sigma12 * Sigma22^-0.5]的奇异值
        SigmaHat11RootInv = torch.linalg.inv(torch.linalg.cholesky(SigmaHat11))
        SigmaHat22RootInv = torch.linalg.inv(torch.linalg.cholesky(SigmaHat22))
        
        Tval = torch.mm(torch.mm(SigmaHat11RootInv, SigmaHat12), SigmaHat22RootInv)
        
        # SVD
        U, S, V = torch.svd(Tval)
        
        # 使用前k个奇异值
        if self.use_all_singular_values:
            corr = torch.sum(S)
        else:
            corr = torch.sum(S[:self.outdim_size])
        
        # 损失：负相关性（最小化负相关 = 最大化相关）
        loss = -corr
        
        return loss


if __name__ == "__main__":
    print("测试多模态对齐损失...")
    print("=" * 60)
    
    # 创建测试数据
    B, T, D = 4, 16, 256
    
    # 情况1：对齐的特征（相似）
    joint_feat_aligned = torch.randn(B, T, D)
    mesh_feat_aligned = joint_feat_aligned + torch.randn(B, T, D) * 0.1
    
    # 情况2：不对齐的特征（随机）
    joint_feat_misaligned = torch.randn(B, T, D)
    mesh_feat_misaligned = torch.randn(B, T, D)
    
    # 测试MultiModalAlignmentLoss
    print("1. 测试 MultiModalAlignmentLoss (MSE)...")
    alignment_criterion = MultiModalAlignmentLoss(loss_type='mse')
    
    loss_aligned = alignment_criterion(joint_feat_aligned, mesh_feat_aligned)
    loss_misaligned = alignment_criterion(joint_feat_misaligned, mesh_feat_misaligned)
    
    print(f"对齐特征的损失: {loss_aligned.item():.4f}")
    print(f"不对齐特征的损失: {loss_misaligned.item():.4f}")
    print("（不对齐的损失应该更大 ✓）")
    
    # 测试余弦相似度版本
    print("\n2. 测试 MultiModalAlignmentLoss (Cosine)...")
    alignment_criterion_cos = MultiModalAlignmentLoss(loss_type='cosine')
    
    loss_aligned_cos = alignment_criterion_cos(joint_feat_aligned, mesh_feat_aligned)
    loss_misaligned_cos = alignment_criterion_cos(joint_feat_misaligned, mesh_feat_misaligned)
    
    print(f"对齐特征的损失: {loss_aligned_cos.item():.4f}")
    print(f"不对齐特征的损失: {loss_misaligned_cos.item():.4f}")
    
    # 测试CrossModalContrastiveLoss
    print("\n3. 测试 CrossModalContrastiveLoss...")
    cross_modal_criterion = CrossModalContrastiveLoss(temperature=0.07)
    
    # 序列级特征（平均池化）
    joint_feat_seq = joint_feat_aligned.mean(dim=1)  # (B, D)
    mesh_feat_seq = mesh_feat_aligned.mean(dim=1)
    
    loss = cross_modal_criterion(joint_feat_seq, mesh_feat_seq)
    print(f"跨模态对比损失: {loss.item():.4f}")
    
    # 测试梯度
    loss.backward()
    print("梯度计算正常 ✓")
    
    # 测试CanonicalCorrelationLoss
    print("\n4. 测试 CanonicalCorrelationLoss...")
    cca_criterion = CanonicalCorrelationLoss(outdim_size=64)
    
    H1 = torch.randn(32, 128)
    H2 = torch.randn(32, 128)
    
    loss_cca = cca_criterion(H1, H2)
    print(f"CCA损失: {loss_cca.item():.4f}")
    
    # 对比对齐和不对齐的CCA损失
    H1_aligned = torch.randn(32, 128)
    H2_aligned = H1_aligned + torch.randn(32, 128) * 0.1
    H2_misaligned = torch.randn(32, 128)
    
    loss_cca_aligned = cca_criterion(H1_aligned, H2_aligned)
    loss_cca_misaligned = cca_criterion(H1_aligned, H2_misaligned)
    
    print(f"对齐特征的CCA损失: {loss_cca_aligned.item():.4f}")
    print(f"不对齐特征的CCA损失: {loss_cca_misaligned.item():.4f}")
    
    # 验证对齐损失的作用
    print("\n5. 验证对齐损失的优化效果...")
    joint_feat = torch.randn(B, T, D, requires_grad=True)
    mesh_feat = torch.randn(B, T, D)
    
    optimizer = torch.optim.Adam([joint_feat], lr=0.01)
    
    print("优化前:")
    with torch.no_grad():
        cos_sim = F.cosine_similarity(
            joint_feat.mean(dim=1), 
            mesh_feat.mean(dim=1), 
            dim=-1
        ).mean()
        print(f"  平均余弦相似度: {cos_sim.item():.4f}")
    
    # 优化几步
    for _ in range(10):
        optimizer.zero_grad()
        loss = alignment_criterion(joint_feat, mesh_feat)
        loss.backward()
        optimizer.step()
    
    print("优化后:")
    with torch.no_grad():
        cos_sim = F.cosine_similarity(
            joint_feat.mean(dim=1), 
            mesh_feat.mean(dim=1), 
            dim=-1
        ).mean()
        print(f"  平均余弦相似度: {cos_sim.item():.4f}")
    print("（相似度应该提高 ✓）")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
