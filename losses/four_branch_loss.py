"""
四分支对比重建损失函数
实现老师设计的完整4行对比学习架构：

第一行：原始 vs 平移旋转增广 → L_spatial（拉近）
第二行：原始 vs 负样本 → L_neg（推远）
第三行：joints特征 vs mesh特征 → L_modal（多模态对齐）
第四行：原始 vs 动作变化增广 → L_action（拉近）

优化点：
1. 特征归一化：对比学习前先L2归一化，让距离在合理范围
2. 余弦相似度：用余弦距离替代欧氏距离，更稳定
3. 硬负样本挖掘：batch内找最难的负样本
4. 温度参数：控制对比学习的难度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourBranchContrastiveLoss(nn.Module):
    """
    四分支对比重建损失（InfoNCE版本）
    
    改进：
    1. 使用 InfoNCE loss 替代 triplet loss，防止 feature collapse
    2. Batch 内所有样本互为负样本
    3. 温度参数控制对比难度
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # 重建损失权重
        self.w_recon = getattr(config.LOSS, 'RECONSTRUCTION_WEIGHT', 1e-5)
        
        # 对比损失权重
        self.w_spatial = getattr(config.LOSS, 'SPATIAL_WEIGHT', 1.0)   # 第一行
        self.w_neg = getattr(config.LOSS, 'NEGATIVE_WEIGHT', 1.0)      # 第二行
        self.w_modal = getattr(config.LOSS, 'MODAL_WEIGHT', 0.5)       # 第三行
        self.w_action = getattr(config.LOSS, 'ACTION_WEIGHT', 1.0)     # 第四行
        
        # 分类损失权重（老师说不用分类器，设为0）
        # self.w_cls = getattr(config.LOSS, 'CLASSIFICATION_WEIGHT', 0.0)
        
        # margin for negative pairs (用于备选的triplet loss)
        self.margin = getattr(config.LOSS, 'NEGATIVE_MARGIN', 2.0)
        
        # 距离类型：'l1', 'l2', 'cosine'
        self.distance_type = getattr(config.LOSS, 'DISTANCE_TYPE', 'l2')
        
        # 是否归一化特征
        self.normalize_features = getattr(config.LOSS, 'NORMALIZE_FEATURES', True)
        
        # 温度参数（InfoNCE的关键参数，越小对比越难）
        self.temperature = getattr(config.LOSS, 'TEMPERATURE', 0.07)
        
        # 是否使用 InfoNCE（推荐开启）
        self.use_infonce = getattr(config.LOSS, 'USE_INFONCE', True)
        
    def normalize(self, feat):
        """L2归一化"""
        if self.normalize_features:
            return F.normalize(feat, p=2, dim=-1)
        return feat
    
    def compute_distance(self, feat1, feat2):
        """计算两个特征之间的距离"""
        # 先展平特征（如果是多维的）
        if feat1.dim() > 2:
            feat1 = feat1.view(feat1.size(0), -1)
            feat2 = feat2.view(feat2.size(0), -1)
        
        if self.normalize_features:
            # 归一化后用余弦距离
            feat1_norm = F.normalize(feat1, p=2, dim=-1)
            feat2_norm = F.normalize(feat2, p=2, dim=-1)
            # 余弦距离 = 1 - 余弦相似度，范围[0, 2]
            cos_sim = (feat1_norm * feat2_norm).sum(dim=-1).mean()
            distance = 1 - cos_sim
            
            # 添加一个小的epsilon防止完全为0
            # 同时用欧氏距离作为补充信号
            euclidean = torch.sqrt(((feat1 - feat2) ** 2).sum(dim=-1) + 1e-8).mean()
            # 混合距离：主要用余弦，欧氏作为补充
            return distance + 0.01 * euclidean
        else:
            # 不归一化时用原始距离
            if self.distance_type == 'l1':
                return F.l1_loss(feat1, feat2, reduction='mean')
            elif self.distance_type == 'cosine':
                cos_sim = F.cosine_similarity(feat1, feat2, dim=-1).mean()
                return 1 - cos_sim
            else:  # l2
                # 用欧氏距离而不是MSE，更直观
                return torch.sqrt(((feat1 - feat2) ** 2).sum(dim=-1) + 1e-8).mean()
    
    def compute_recon_loss(self, pred, gt):
        """计算重建损失（归一化到合理范围）"""
        loss = 0.0
        
        if 'joints' in pred and 'joints' in gt:
            joint_loss = F.mse_loss(pred['joints'], gt['joints'])
            loss += joint_loss
        
        if 'mesh' in pred and 'mesh' in gt:
            # mesh有6890个顶点，loss会很大，需要降权
            mesh_loss = F.mse_loss(pred['mesh'], gt['mesh'])
            loss += 0.1 * mesh_loss
        
        return loss
    
    def hard_negative_mining(self, feat_orig, feat_neg):
        """
        硬负样本挖掘：在batch内找最难的负样本
        返回最难负样本的距离
        """
        B = feat_orig.size(0)
        feat_orig = self.normalize(feat_orig)
        feat_neg = self.normalize(feat_neg)
        
        # 计算所有pair的距离矩阵
        # (B, D) x (D, B) -> (B, B)
        if self.distance_type == 'cosine':
            sim_matrix = torch.mm(feat_orig, feat_neg.t())  # 相似度
            dist_matrix = 1 - sim_matrix  # 距离
        else:
            # 欧氏距离
            dist_matrix = torch.cdist(feat_orig, feat_neg, p=2)
        
        # 找每个样本最难的负样本（距离最小的）
        # 排除对角线（自己和自己）
        mask = torch.eye(B, device=feat_orig.device).bool()
        dist_matrix = dist_matrix.masked_fill(mask, float('inf'))
        
        hard_neg_dist = dist_matrix.min(dim=1)[0]  # (B,)
        
        return hard_neg_dist.mean()
    
    def forward(self, outputs_orig, outputs_spatial, outputs_neg, outputs_action,
                gt_orig, gt_neg,
                joint_features=None, mesh_features=None,
                labels_orig=None, labels_neg=None):
        """
        Args:
            outputs_orig: 原始样本输出 {'latent', 'reconstructed', 'logits'}
            outputs_spatial: 平移旋转增广输出
            outputs_neg: 负样本输出
            outputs_action: 动作变化增广输出
            gt_orig: 原始样本GT {'joints', 'mesh'}
            gt_neg: 负样本GT
            joint_features: (可选) 仅关节编码的特征，用于多模态对齐
            mesh_features: (可选) 仅网格编码的特征，用于多模态对齐
            labels_orig: (可选) 原始样本标签，用于分类损失
            labels_neg: (可选) 负样本标签，用于分类损失
        
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失详情
        """
        loss_dict = {}
        
        # ============ 重建损失 ============
        L_recon_orig = self.compute_recon_loss(outputs_orig['reconstructed'], gt_orig)
        L_recon_spatial = self.compute_recon_loss(outputs_spatial['reconstructed'], gt_orig)
        L_recon_neg = self.compute_recon_loss(outputs_neg['reconstructed'], gt_neg)
        L_recon_action = self.compute_recon_loss(outputs_action['reconstructed'], gt_orig)
        
        total_recon = L_recon_orig + L_recon_spatial + L_recon_neg + L_recon_action
        
        loss_dict['L_recon_orig'] = L_recon_orig.item()
        loss_dict['L_recon_spatial'] = L_recon_spatial.item()
        loss_dict['L_recon_neg'] = L_recon_neg.item()
        loss_dict['L_recon_action'] = L_recon_action.item()
        loss_dict['total_recon'] = total_recon.item()
        
        # ============ 对比损失 ============
        feat_orig = outputs_orig['latent']
        feat_spatial = outputs_spatial['latent']
        feat_neg = outputs_neg['latent']
        feat_action = outputs_action['latent']
        
        if self.use_infonce:
            # ========== InfoNCE Loss（推荐）==========
            # 归一化特征
            feat_orig_norm = F.normalize(feat_orig, dim=-1)
            feat_spatial_norm = F.normalize(feat_spatial, dim=-1)
            feat_neg_norm = F.normalize(feat_neg, dim=-1)
            feat_action_norm = F.normalize(feat_action, dim=-1)
            
            # 第一行 + 第二行：spatial 作为正样本，batch内其他样本作为负样本
            L_spatial_infonce = self.infonce_loss_batch(
                feat_orig_norm, feat_spatial_norm, self.temperature
            )
            loss_dict['L_spatial'] = L_spatial_infonce.item()
            
            # 第四行：action 作为正样本
            L_action_infonce = self.infonce_loss_batch(
                feat_orig_norm, feat_action_norm, self.temperature
            )
            loss_dict['L_action'] = L_action_infonce.item()
            
            # 额外的负样本推远（使用显式负样本）
            L_neg = self.infonce_loss_with_neg(
                feat_orig_norm, feat_spatial_norm, feat_neg_norm, self.temperature
            )
            loss_dict['L_neg'] = L_neg.item()
            
            # 记录距离信息（用于监控）
            with torch.no_grad():
                dist_pos = 1 - (feat_orig_norm * feat_spatial_norm).sum(dim=-1).mean()
                dist_neg = 1 - (feat_orig_norm * feat_neg_norm).sum(dim=-1).mean()
                loss_dict['dist_pos'] = dist_pos.item()
                loss_dict['dist_neg'] = dist_neg.item()
            
        else:
            # ========== 原始 Triplet Loss ==========
            # 第一行：平移旋转增广 - 拉近
            L_spatial = self.compute_distance(feat_orig, feat_spatial)
            loss_dict['L_spatial'] = L_spatial.item()
            
            # 第二行：负样本 - 推远
            dist_pos = self.compute_distance(feat_orig, feat_spatial)
            dist_neg = self.compute_distance(feat_orig, feat_neg)
            
            triplet_loss = F.relu(dist_pos - dist_neg + self.margin)
            push_loss = F.relu(self.margin - dist_neg)
            L_neg = triplet_loss + 0.5 * push_loss
            
            loss_dict['L_neg'] = L_neg.item()
            loss_dict['dist_pos'] = dist_pos.item()
            loss_dict['dist_neg'] = dist_neg.item()
            
            # 第四行：动作变化增广 - 拉近
            L_action = self.compute_distance(feat_orig, feat_action)
            loss_dict['L_action'] = L_action.item()
            
            L_spatial_infonce = L_spatial
            L_action_infonce = L_action
        
        # 第三行：多模态对齐
        L_modal = torch.tensor(0.0, device=feat_orig.device)
        if joint_features is not None and mesh_features is not None:
            L_modal = self.compute_distance(joint_features, mesh_features)
            loss_dict['L_modal'] = L_modal.item()
        else:
            loss_dict['L_modal'] = 0.0
        
        # ============ 特征多样性损失（防止崩塌） ============
        L_diversity = self.feature_diversity_loss(feat_orig)
        loss_dict['L_diversity'] = L_diversity.item()
        
        # ============ 分类损失（老师说不用分类器，已移除）============
        # 不用分类器更高级，直接用隐空间特征做内积进行二分类
        loss_dict['L_cls'] = 0.0
        
        # ============ 总损失 ============
        # 多样性损失权重（惩罚特征过于相似）
        w_diversity = 0.1
        
        if self.use_infonce:
            total_loss = (
                self.w_recon * total_recon +
                self.w_spatial * L_spatial_infonce +
                self.w_neg * L_neg +
                self.w_modal * L_modal +
                self.w_action * L_action_infonce +
                w_diversity * L_diversity
            )
        else:
            total_loss = (
                self.w_recon * total_recon +
                self.w_spatial * L_spatial +
                self.w_neg * L_neg +
                self.w_modal * L_modal +
                self.w_action * L_action +
                w_diversity * L_diversity
            )
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict
    
    def infonce_loss_batch(self, anchor, positive, temperature=0.07):
        """
        InfoNCE Loss（batch内对比）- 改进版
        
        anchor[i] 和 positive[i] 是正样本对
        anchor[i] 和 positive[j] (j!=i) 是负样本对
        """
        B = anchor.size(0)
        if B < 2:
            return torch.tensor(0.0, device=anchor.device)
        
        # 计算相似度矩阵 (B, B)
        sim_matrix = torch.mm(anchor, positive.t()) / temperature
        
        # 对角线是正样本，其他是负样本
        labels = torch.arange(B, device=anchor.device)
        
        # 交叉熵损失
        loss = F.cross_entropy(sim_matrix, labels)
        
        return loss
    
    def infonce_loss_with_neg(self, anchor, positive, negative, temperature=0.07):
        """
        InfoNCE Loss（带显式负样本）- 改进版
        
        正样本：anchor[i] 和 positive[i]
        负样本：anchor[i] 和 negative[j] (所有j)，以及 batch 内其他 positive
        """
        B = anchor.size(0)
        if B < 2:
            return torch.tensor(0.0, device=anchor.device)
        
        # 正样本相似度 (B,)
        pos_sim = (anchor * positive).sum(dim=-1, keepdim=True) / temperature  # (B, 1)
        
        # 显式负样本相似度 (B, B) - anchor[i] vs negative[j]
        neg_sim = torch.mm(anchor, negative.t()) / temperature  # (B, B)
        
        # batch内其他positive作为负样本 (B, B)
        batch_neg_sim = torch.mm(anchor, positive.t()) / temperature
        # 移除对角线（自己不是自己的负样本）
        mask = torch.eye(B, device=anchor.device).bool()
        batch_neg_sim = batch_neg_sim.masked_fill(mask, float('-inf'))
        
        # 合并所有负样本: [正样本, 显式负样本, batch内负样本]
        # logits shape: (B, 1 + B + B-1) 但简化为 (B, 1 + B)
        logits = torch.cat([pos_sim, neg_sim], dim=1)  # (B, 1+B)
        labels = torch.zeros(B, dtype=torch.long, device=anchor.device)  # 正样本在位置0
        
        loss = F.cross_entropy(logits, labels)
        
        return loss
    
    def feature_diversity_loss(self, features):
        """
        特征多样性损失 - 防止所有特征崩塌到同一点
        鼓励batch内不同样本的特征有差异
        """
        B = features.size(0)
        if B < 2:
            return torch.tensor(0.0, device=features.device)
        
        # 归一化
        features_norm = F.normalize(features, dim=-1)
        
        # 计算相似度矩阵
        sim_matrix = torch.mm(features_norm, features_norm.t())  # (B, B)
        
        # 移除对角线
        mask = torch.eye(B, device=features.device).bool()
        off_diag = sim_matrix.masked_select(~mask)
        
        # 惩罚过高的相似度（鼓励多样性）
        # 如果所有特征相同，off_diag全是1，loss很大
        diversity_loss = off_diag.mean()  # 越小越好
        
        return diversity_loss


class FourBranchContrastiveLossV2(nn.Module):
    """
    四分支对比损失 V2
    支持更灵活的配置和InfoNCE损失
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # 权重
        self.w_recon = getattr(config.LOSS, 'RECONSTRUCTION_WEIGHT', 0.5)
        self.w_spatial = getattr(config.LOSS, 'SPATIAL_WEIGHT', 0.5)
        self.w_neg = getattr(config.LOSS, 'NEGATIVE_WEIGHT', 0.5)
        self.w_modal = getattr(config.LOSS, 'MODAL_WEIGHT', 0.3)
        self.w_action = getattr(config.LOSS, 'ACTION_WEIGHT', 0.5)
        
        self.margin = getattr(config.LOSS, 'NEGATIVE_MARGIN', 1.0)
        self.temperature = getattr(config.LOSS, 'TEMPERATURE', 0.07)
        
        # 使用InfoNCE还是简单距离
        self.use_infonce = getattr(config.LOSS, 'USE_INFONCE', False)
        
    def infonce_loss(self, anchor, positive, negatives, temperature=0.07):
        """
        InfoNCE损失
        
        Args:
            anchor: (B, D) 锚点特征
            positive: (B, D) 正样本特征
            negatives: (B, D) 或 (B, N, D) 负样本特征
        """
        # 归一化
        anchor = F.normalize(anchor, dim=-1)
        positive = F.normalize(positive, dim=-1)
        
        # 正样本相似度
        pos_sim = torch.sum(anchor * positive, dim=-1) / temperature  # (B,)
        
        # 负样本相似度
        if negatives.dim() == 2:
            negatives = negatives.unsqueeze(1)  # (B, 1, D)
        negatives = F.normalize(negatives, dim=-1)
        neg_sim = torch.bmm(anchor.unsqueeze(1), negatives.transpose(1, 2)).squeeze(1) / temperature  # (B, N)
        
        # InfoNCE
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # (B, 1+N)
        labels = torch.zeros(anchor.size(0), dtype=torch.long, device=anchor.device)
        
        loss = F.cross_entropy(logits, labels)
        return loss
    
    def forward(self, outputs_orig, outputs_spatial, outputs_neg, outputs_action,
                gt_orig, gt_neg,
                joint_features=None, mesh_features=None):
        """前向传播"""
        loss_dict = {}
        
        # 重建损失
        L_recon = torch.tensor(0.0, device=outputs_orig['latent'].device)
        for name, outputs, gt in [
            ('orig', outputs_orig, gt_orig),
            ('spatial', outputs_spatial, gt_orig),
            ('neg', outputs_neg, gt_neg),
            ('action', outputs_action, gt_orig)
        ]:
            if 'reconstructed' in outputs:
                recon = outputs['reconstructed']
                loss = F.mse_loss(recon['joints'], gt['joints'])
                if 'mesh' in recon and 'mesh' in gt:
                    loss += 0.5 * F.mse_loss(recon['mesh'], gt['mesh'])
                L_recon += loss
                loss_dict[f'L_recon_{name}'] = loss.item()
        
        loss_dict['total_recon'] = L_recon.item()
        
        # 获取特征
        feat_orig = outputs_orig['latent']
        feat_spatial = outputs_spatial['latent']
        feat_neg = outputs_neg['latent']
        feat_action = outputs_action['latent']
        
        if self.use_infonce:
            # 使用InfoNCE损失
            # 第一行 + 第二行：spatial作为正样本，neg作为负样本
            L_spatial_neg = self.infonce_loss(feat_orig, feat_spatial, feat_neg, self.temperature)
            loss_dict['L_spatial_neg'] = L_spatial_neg.item()
            
            # 第四行：action作为正样本
            L_action_neg = self.infonce_loss(feat_orig, feat_action, feat_neg, self.temperature)
            loss_dict['L_action_neg'] = L_action_neg.item()
            
            L_contrast = L_spatial_neg + L_action_neg
        else:
            # 使用简单距离损失
            L_spatial = F.mse_loss(feat_orig, feat_spatial)
            loss_dict['L_spatial'] = L_spatial.item()
            
            dist_neg = F.mse_loss(feat_orig, feat_neg)
            L_neg = F.relu(self.margin - dist_neg)
            loss_dict['L_neg'] = L_neg.item()
            loss_dict['dist_neg'] = dist_neg.item()
            
            L_action = F.mse_loss(feat_orig, feat_action)
            loss_dict['L_action'] = L_action.item()
            
            L_contrast = (self.w_spatial * L_spatial + 
                         self.w_neg * L_neg + 
                         self.w_action * L_action)
        
        # 多模态对齐
        L_modal = torch.tensor(0.0, device=feat_orig.device)
        if joint_features is not None and mesh_features is not None:
            L_modal = F.mse_loss(joint_features, mesh_features)
            loss_dict['L_modal'] = L_modal.item()
        
        # 总损失
        total_loss = self.w_recon * L_recon + L_contrast + self.w_modal * L_modal
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict


if __name__ == "__main__":
    print("=" * 60)
    print("测试四分支对比损失")
    print("=" * 60)
    
    from easydict import EasyDict as edict
    
    # 配置
    config = edict()
    config.LOSS = edict()
    config.LOSS.RECONSTRUCTION_WEIGHT = 0.5
    config.LOSS.SPATIAL_WEIGHT = 0.5
    config.LOSS.NEGATIVE_WEIGHT = 0.5
    config.LOSS.MODAL_WEIGHT = 0.3
    config.LOSS.ACTION_WEIGHT = 0.5
    config.LOSS.NEGATIVE_MARGIN = 1.0
    config.LOSS.DISTANCE_TYPE = 'l2'
    
    # 创建损失函数
    criterion = FourBranchContrastiveLoss(config)
    
    # 模拟数据
    B, T, D = 4, 16, 128
    
    def make_outputs(similar_to=None, noise_level=0.1):
        if similar_to is not None:
            latent = similar_to + noise_level * torch.randn(B, D)
        else:
            latent = torch.randn(B, D)
        return {
            'latent': latent,
            'reconstructed': {
                'joints': torch.randn(B, T, 24, 3),
                'mesh': torch.randn(B, T, 6890, 3)
            }
        }
    
    # 原始样本
    outputs_orig = make_outputs()
    
    # 平移旋转增广（应该和原始相似）
    outputs_spatial = make_outputs(similar_to=outputs_orig['latent'], noise_level=0.1)
    
    # 负样本（应该和原始不同）
    outputs_neg = make_outputs()
    
    # 动作变化增广（应该和原始相似）
    outputs_action = make_outputs(similar_to=outputs_orig['latent'], noise_level=0.15)
    
    # GT
    gt_orig = {'joints': torch.randn(B, T, 24, 3), 'mesh': torch.randn(B, T, 6890, 3)}
    gt_neg = {'joints': torch.randn(B, T, 24, 3), 'mesh': torch.randn(B, T, 6890, 3)}
    
    # 多模态特征
    joint_features = torch.randn(B, D)
    mesh_features = joint_features + 0.1 * torch.randn(B, D)  # 相似
    
    # 计算损失
    loss, loss_dict = criterion(
        outputs_orig, outputs_spatial, outputs_neg, outputs_action,
        gt_orig, gt_neg,
        joint_features, mesh_features
    )
    
    print("\n损失详情:")
    print("-" * 40)
    print("重建损失:")
    print(f"  L_recon_orig:    {loss_dict['L_recon_orig']:.4f}")
    print(f"  L_recon_spatial: {loss_dict['L_recon_spatial']:.4f}")
    print(f"  L_recon_neg:     {loss_dict['L_recon_neg']:.4f}")
    print(f"  L_recon_action:  {loss_dict['L_recon_action']:.4f}")
    print(f"  total_recon:     {loss_dict['total_recon']:.4f}")
    print("-" * 40)
    print("对比损失:")
    print(f"  L_spatial (第一行-拉近): {loss_dict['L_spatial']:.4f}")
    print(f"  L_neg (第二行-推远):     {loss_dict['L_neg']:.4f}")
    print(f"  dist_neg:                {loss_dict['dist_neg']:.4f}")
    print(f"  L_modal (第三行-对齐):   {loss_dict['L_modal']:.4f}")
    print(f"  L_action (第四行-拉近):  {loss_dict['L_action']:.4f}")
    print("-" * 40)
    print(f"总损失: {loss_dict['total']:.4f}")
    
    # 测试梯度
    loss.backward()
    print("\n✓ 梯度计算正常")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
