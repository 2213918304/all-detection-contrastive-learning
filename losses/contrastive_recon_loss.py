"""
对比重建损失函数
实现老师要求的5个Loss架构：
- L1: 原始样本重建损失 (坐标1 - GT)
- L2: 增广样本重建损失 (坐标2 - GT)  
- L3: 负样本重建损失 (坐标3 - GT3)
- L4: 正样本对齐 (feat1 - feat2) - 拉近
- L5: 负样本推远 (feat1 - feat3) - 推远
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveReconstructionLoss(nn.Module):
    """
    对比重建损失
    
    架构：
    输入1(原始) → 编码器 → 特征1 → 解码器 → 坐标1
    输入2(增广) → 编码器 → 特征2 → 解码器 → 坐标2
    输入3(负样本) → 编码器 → 特征3 → 解码器 → 坐标3
    
    约束：
    - 特征1 ↔ 特征2：拉近（正样本）
    - 特征1 ↔ 特征3：推远（负样本）
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # 损失权重
        self.w_recon = getattr(config.LOSS, 'RECONSTRUCTION_WEIGHT', 1.0)
        self.w_positive = getattr(config.LOSS, 'POSITIVE_WEIGHT', 1.0)  # L4权重
        self.w_negative = getattr(config.LOSS, 'NEGATIVE_WEIGHT', 1.0)  # L5权重
        
        # margin for negative pairs
        self.margin = getattr(config.LOSS, 'NEGATIVE_MARGIN', 1.0)
        
        # 距离类型：'l1' 或 'l2'
        self.distance_type = getattr(config.LOSS, 'DISTANCE_TYPE', 'l2')
        
    def compute_distance(self, feat1, feat2):
        """计算两个特征之间的距离"""
        if self.distance_type == 'l1':
            return F.l1_loss(feat1, feat2, reduction='mean')
        else:  # l2
            return F.mse_loss(feat1, feat2, reduction='mean')
    
    def compute_recon_loss(self, pred, gt):
        """计算重建损失（归一化到合理范围）"""
        loss = 0.0
        loss_dict = {}
        
        # 关节重建损失
        if 'joints' in pred and 'joints' in gt:
            joint_loss = F.mse_loss(pred['joints'], gt['joints'])
            loss += joint_loss
            loss_dict['joint_recon'] = joint_loss.item()
        
        # 网格重建损失（mesh有6890个顶点，loss会很大，需要降权）
        if 'mesh' in pred and 'mesh' in gt:
            mesh_loss = F.mse_loss(pred['mesh'], gt['mesh'])
            loss += 0.1 * mesh_loss  # 降低mesh权重
            loss_dict['mesh_recon'] = mesh_loss.item()
        
        return loss, loss_dict
    
    def forward(self, outputs_orig, outputs_aug, outputs_neg, 
                gt_orig, gt_aug, gt_neg):
        """
        Args:
            outputs_orig: 原始样本的模型输出 {'latent', 'reconstructed'}
            outputs_aug: 增广样本的模型输出 {'latent', 'reconstructed'}
            outputs_neg: 负样本的模型输出 {'latent', 'reconstructed'}
            gt_orig: 原始样本的GT姿态 {'joints', 'mesh'}
            gt_aug: 增广样本的GT姿态（应该和gt_orig相同）
            gt_neg: 负样本的GT姿态
        
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失详情
        """
        loss_dict = {}
        
        # ============ 重建损失 ============
        # L1: 原始样本重建损失
        loss_recon1, recon1_dict = self.compute_recon_loss(
            outputs_orig['reconstructed'], gt_orig
        )
        loss_dict['L1_recon_orig'] = loss_recon1.item()
        
        # L2: 增广样本重建损失
        loss_recon2, recon2_dict = self.compute_recon_loss(
            outputs_aug['reconstructed'], gt_aug
        )
        loss_dict['L2_recon_aug'] = loss_recon2.item()
        
        # L3: 负样本重建损失
        loss_recon3, recon3_dict = self.compute_recon_loss(
            outputs_neg['reconstructed'], gt_neg
        )
        loss_dict['L3_recon_neg'] = loss_recon3.item()
        
        # 总重建损失
        total_recon = loss_recon1 + loss_recon2 + loss_recon3
        loss_dict['total_recon'] = total_recon.item()
        
        # ============ 对比损失 ============
        feat_orig = outputs_orig['latent']
        feat_aug = outputs_aug['latent']
        feat_neg = outputs_neg['latent']
        
        # L4: 正样本对齐（原始-增广距离越近越好）
        loss_positive = self.compute_distance(feat_orig, feat_aug)
        loss_dict['L4_positive'] = loss_positive.item()
        
        # L5: 负样本推远（原始-负样本距离越远越好）
        dist_negative = self.compute_distance(feat_orig, feat_neg)
        loss_dict['dist_negative'] = dist_negative.item()
        
        # 使用 margin loss: max(0, margin - distance)
        # 或者直接用 -distance
        if self.margin > 0:
            loss_negative = F.relu(self.margin - dist_negative)
        else:
            loss_negative = -dist_negative
        loss_dict['L5_negative'] = loss_negative.item()
        
        # ============ 总损失 ============
        total_loss = (
            self.w_recon * total_recon +
            self.w_positive * loss_positive +
            self.w_negative * loss_negative
        )
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict


class ContrastiveReconstructionLossV2(nn.Module):
    """
    对比重建损失 V2
    更灵活的实现，支持batch内负样本采样
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # 损失权重
        self.w_recon = getattr(config.LOSS, 'RECONSTRUCTION_WEIGHT', 1.0)
        self.w_positive = getattr(config.LOSS, 'POSITIVE_WEIGHT', 0.5)
        self.w_negative = getattr(config.LOSS, 'NEGATIVE_WEIGHT', 0.5)
        
        # margin
        self.margin = getattr(config.LOSS, 'NEGATIVE_MARGIN', 1.0)
        
    def forward(self, feat_orig, feat_aug, feat_neg,
                recon_orig, recon_aug, recon_neg,
                gt_orig, gt_neg):
        """
        简化版接口
        
        Args:
            feat_orig: (B, D) 原始样本特征
            feat_aug: (B, D) 增广样本特征
            feat_neg: (B, D) 负样本特征
            recon_orig: dict 原始样本重建
            recon_aug: dict 增广样本重建
            recon_neg: dict 负样本重建
            gt_orig: dict 原始样本GT（也是增广样本的GT）
            gt_neg: dict 负样本GT
        """
        loss_dict = {}
        
        # === 重建损失 ===
        # L1
        L1 = F.mse_loss(recon_orig['joints'], gt_orig['joints'])
        if 'mesh' in recon_orig:
            L1 = L1 + 0.5 * F.mse_loss(recon_orig['mesh'], gt_orig['mesh'])
        loss_dict['L1'] = L1.item()
        
        # L2
        L2 = F.mse_loss(recon_aug['joints'], gt_orig['joints'])  # 增广的GT和原始一样
        if 'mesh' in recon_aug:
            L2 = L2 + 0.5 * F.mse_loss(recon_aug['mesh'], gt_orig['mesh'])
        loss_dict['L2'] = L2.item()
        
        # L3
        L3 = F.mse_loss(recon_neg['joints'], gt_neg['joints'])
        if 'mesh' in recon_neg:
            L3 = L3 + 0.5 * F.mse_loss(recon_neg['mesh'], gt_neg['mesh'])
        loss_dict['L3'] = L3.item()
        
        # === 对比损失 ===
        # L4: 正样本拉近
        L4 = F.mse_loss(feat_orig, feat_aug)
        loss_dict['L4'] = L4.item()
        
        # L5: 负样本推远
        dist_neg = torch.mean((feat_orig - feat_neg) ** 2)
        L5 = F.relu(self.margin - dist_neg)  # margin loss
        loss_dict['L5'] = L5.item()
        loss_dict['dist_neg'] = dist_neg.item()
        
        # === 总损失 ===
        total_loss = (
            self.w_recon * (L1 + L2 + L3) +
            self.w_positive * L4 +
            self.w_negative * L5
        )
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict


if __name__ == "__main__":
    print("=" * 60)
    print("测试对比重建损失")
    print("=" * 60)
    
    from easydict import EasyDict as edict
    
    # 配置
    config = edict()
    config.LOSS = edict()
    config.LOSS.RECONSTRUCTION_WEIGHT = 1.0
    config.LOSS.POSITIVE_WEIGHT = 0.5
    config.LOSS.NEGATIVE_WEIGHT = 0.5
    config.LOSS.NEGATIVE_MARGIN = 1.0
    config.LOSS.DISTANCE_TYPE = 'l2'
    
    # 创建损失函数
    criterion = ContrastiveReconstructionLoss(config)
    
    # 模拟数据
    B, T, D = 4, 16, 128
    
    outputs_orig = {
        'latent': torch.randn(B, D),
        'reconstructed': {
            'joints': torch.randn(B, T, 24, 3),
            'mesh': torch.randn(B, T, 6890, 3)
        }
    }
    outputs_aug = {
        'latent': outputs_orig['latent'] + 0.1 * torch.randn(B, D),  # 相似
        'reconstructed': {
            'joints': torch.randn(B, T, 24, 3),
            'mesh': torch.randn(B, T, 6890, 3)
        }
    }
    outputs_neg = {
        'latent': torch.randn(B, D),  # 不同
        'reconstructed': {
            'joints': torch.randn(B, T, 24, 3),
            'mesh': torch.randn(B, T, 6890, 3)
        }
    }
    
    gt_orig = {
        'joints': torch.randn(B, T, 24, 3),
        'mesh': torch.randn(B, T, 6890, 3)
    }
    gt_aug = gt_orig  # 增广的GT和原始一样
    gt_neg = {
        'joints': torch.randn(B, T, 24, 3),
        'mesh': torch.randn(B, T, 6890, 3)
    }
    
    # 计算损失
    loss, loss_dict = criterion(outputs_orig, outputs_aug, outputs_neg,
                                gt_orig, gt_aug, gt_neg)
    
    print("\n损失详情:")
    for k, v in loss_dict.items():
        print(f"  {k}: {v:.6f}")
    
    # 测试梯度
    loss.backward()
    print("\n✓ 梯度计算正常")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
