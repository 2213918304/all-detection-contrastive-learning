"""
组合损失函数（包含重建损失）
用于摔倒检测的编码器-解码器架构

Total Loss = λ1·L_cls + λ2·L_recon + λ3·L_contrast + λ4·L_reg
"""

import torch
import torch.nn as nn

from .classification_loss import ClassificationLoss, FocalLoss
from .contrastive_loss import SupConLoss
from .regularization_loss import RegularizationLoss
from .reconstruction_loss import ReconstructionLoss


class CombinedLossWithReconstruction(nn.Module):
    """
    组合损失（摔倒检测专用）
    包含：分类 + 重建 + 对比 + 正则化
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # 1. 分类损失
        if config.LOSS.CLASSIFICATION_TYPE == 'focal':
            self.classification_loss = FocalLoss(
                num_classes=config.DATASET.NUM_CLASSES,
                alpha=config.LOSS.FOCAL_ALPHA,
                gamma=config.LOSS.FOCAL_GAMMA
            )
        else:
            self.classification_loss = ClassificationLoss(
                num_classes=config.DATASET.NUM_CLASSES,
                label_smoothing=0.1
            )
        
        # 2. 重建损失（新增）
        self.reconstruction_loss = ReconstructionLoss(
            joint_weight=config.LOSS.JOINT_RECON_WEIGHT,
            mesh_weight=config.LOSS.MESH_RECON_WEIGHT,
            joint_loss_type=config.LOSS.JOINT_RECON_TYPE,
            mesh_loss_type=config.LOSS.MESH_RECON_TYPE
        )
        
        # 3. 对比损失
        if config.LOSS.CONTRASTIVE_WEIGHT > 0:
            self.contrastive_loss = SupConLoss(
                temperature=config.LOSS.CONTRASTIVE_TEMPERATURE
            )
        else:
            self.contrastive_loss = None
        
        # 4. 正则化损失
        if config.LOSS.REGULARIZATION_WEIGHT > 0:
            self.regularization_loss = RegularizationLoss()
        else:
            self.regularization_loss = None
        
        # 损失权重
        self.w_cls = config.LOSS.CLASSIFICATION_WEIGHT
        self.w_recon = config.LOSS.RECONSTRUCTION_WEIGHT
        self.w_con = config.LOSS.CONTRASTIVE_WEIGHT
        self.w_reg = getattr(config.LOSS, 'REGULARIZATION_WEIGHT', 0.0)
    
    def forward(self, outputs, labels, gt_poses, mask=None):
        """
        Args:
            outputs: dict (模型输出)
                'logits': (B, num_classes)
                'reconstructed': dict
                    'joints': (B, T, 24, 3)
                    'mesh': (B, T, 6890, 3)
                'latent': (B, latent_dim) [可选]
            labels: (B,) 分类标签
            gt_poses: dict (真实姿态)
                'joints': (B, T, 24, 3)
                'mesh': (B, T, 6890, 3)
            mask: (B, T) padding mask
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的详情
        """
        loss_dict = {}
        
        # 1. 分类损失
        loss_cls = self.classification_loss(outputs['logits'], labels)
        loss_dict['cls'] = loss_cls.item()
        
        # 2. 重建损失
        loss_recon, recon_dict = self.reconstruction_loss(
            pred=outputs['reconstructed'],
            gt=gt_poses,
            mask=mask
        )
        loss_dict.update(recon_dict)
        
        # 3. 对比损失
        if self.contrastive_loss is not None and 'latent' in outputs:
            loss_con = self.contrastive_loss(outputs['latent'], labels)
            loss_dict['contrast'] = loss_con.item()
        else:
            loss_con = 0.0
            loss_dict['contrast'] = 0.0
        
        # 4. 正则化损失
        if self.regularization_loss is not None and 'latent' in outputs:
            loss_reg = self.regularization_loss(outputs['latent'])
            loss_dict['reg'] = loss_reg.item()
        else:
            loss_reg = 0.0
            loss_dict['reg'] = 0.0
        
        # 总损失
        total_loss = (
            self.w_cls * loss_cls +
            self.w_recon * loss_recon +
            self.w_con * loss_con +
            self.w_reg * loss_reg
        )
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict


if __name__ == "__main__":
    print("=" * 60)
    print("测试组合损失（包含重建）")
    print("=" * 60)
    
    # 创建配置
    from easydict import EasyDict as edict
    
    config = edict()
    config.DATASET = edict()
    config.DATASET.NUM_CLASSES = 2
    
    config.LOSS = edict()
    config.LOSS.CLASSIFICATION_TYPE = 'focal'
    config.LOSS.FOCAL_ALPHA = 0.25
    config.LOSS.FOCAL_GAMMA = 2.0
    
    config.LOSS.CLASSIFICATION_WEIGHT = 1.0
    config.LOSS.RECONSTRUCTION_WEIGHT = 0.5
    config.LOSS.CONTRASTIVE_WEIGHT = 0.3
    config.LOSS.REGULARIZATION_WEIGHT = 0.1
    
    config.LOSS.JOINT_RECON_WEIGHT = 1.0
    config.LOSS.MESH_RECON_WEIGHT = 0.5
    config.LOSS.JOINT_RECON_TYPE = 'mse'
    config.LOSS.MESH_RECON_TYPE = 'mse'
    
    config.LOSS.CONTRASTIVE_TEMPERATURE = 0.07
    
    # 创建损失函数
    criterion = CombinedLossWithReconstruction(config)
    print("\n损失函数创建成功!")
    
    # 创建测试数据
    B, T = 4, 16
    
    outputs = {
        'logits': torch.randn(B, 2),
        'reconstructed': {
            'joints': torch.randn(B, T, 24, 3),
            'mesh': torch.randn(B, T, 6890, 3)
        },
        'latent': torch.randn(B, 128)
    }
    
    labels = torch.randint(0, 2, (B,))
    
    gt_poses = {
        'joints': torch.randn(B, T, 24, 3),
        'mesh': torch.randn(B, T, 6890, 3)
    }
    
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 10:] = False  # 第一个样本后几帧mask掉
    
    print(f"\n输入:")
    print(f"  logits: {outputs['logits'].shape}")
    print(f"  重建关节: {outputs['reconstructed']['joints'].shape}")
    print(f"  重建网格: {outputs['reconstructed']['mesh'].shape}")
    print(f"  隐空间: {outputs['latent'].shape}")
    print(f"  标签: {labels.shape}")
    print(f"  GT关节: {gt_poses['joints'].shape}")
    print(f"  GT网格: {gt_poses['mesh'].shape}")
    
    # 计算损失
    print("\n计算损失...")
    total_loss, loss_dict = criterion(outputs, labels, gt_poses, mask)
    
    print(f"\n损失详情:")
    print(f"  分类损失: {loss_dict['cls']:.6f}")
    print(f"  重建损失:")
    print(f"    - 关节: {loss_dict['joint_recon']:.6f}")
    print(f"    - 网格: {loss_dict['mesh_recon']:.6f}")
    print(f"    - 总重建: {loss_dict['total_recon']:.6f}")
    print(f"  对比损失: {loss_dict['contrast']:.6f}")
    print(f"  正则损失: {loss_dict['reg']:.6f}")
    print(f"  总损失: {loss_dict['total']:.6f}")
    
    # 测试梯度
    print("\n测试梯度...")
    total_loss.backward()
    print("  ✓ 梯度计算正常")
    
    # 测试不同权重配置
    print("\n测试不同权重配置...")
    configs = [
        {'cls': 1.0, 'recon': 0.0, 'con': 0.0},  # 只有分类
        {'cls': 1.0, 'recon': 0.5, 'con': 0.0},  # 分类+重建
        {'cls': 1.0, 'recon': 0.5, 'con': 0.3},  # 全部
    ]
    
    for i, weights in enumerate(configs):
        config.LOSS.CLASSIFICATION_WEIGHT = weights['cls']
        config.LOSS.RECONSTRUCTION_WEIGHT = weights['recon']
        config.LOSS.CONTRASTIVE_WEIGHT = weights['con']
        config.LOSS.REGULARIZATION_WEIGHT = 0.0
        
        criterion = CombinedLossWithReconstruction(config)
        loss, _ = criterion(outputs, labels, gt_poses, mask)
        
        print(f"  配置{i+1} (cls={weights['cls']}, recon={weights['recon']}, con={weights['con']}): {loss.item():.6f}")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
    print("=" * 60)
