"""
重建损失函数
用于编码器-解码器架构的姿态重建监督
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class JointReconstructionLoss(nn.Module):
    """
    关节重建损失
    比较重建的关节坐标与真实坐标
    """
    
    def __init__(self, loss_type='mse'):
        """
        Args:
            loss_type: 'mse', 'l1', 'smooth_l1'
        """
        super().__init__()
        self.loss_type = loss_type
        
        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'l1':
            self.criterion = nn.L1Loss()
        elif loss_type == 'smooth_l1':
            self.criterion = nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, pred_joints, gt_joints, mask=None):
        """
        Args:
            pred_joints: (B, T, 24, 3) 预测的关节
            gt_joints: (B, T, 24, 3) 真实的关节
            mask: (B, T) 有效帧的mask (可选)
        Returns:
            loss: 标量
        """
        if mask is not None:
            # 只计算有效帧的损失
            mask = mask.unsqueeze(-1).unsqueeze(-1)  # (B, T, 1, 1)
            pred_joints = pred_joints * mask
            gt_joints = gt_joints * mask
            
            loss = self.criterion(pred_joints, gt_joints)
            # 归一化（避免mask导致的loss scale变化）
            loss = loss * (mask.numel() / (mask.sum() + 1e-8))
        else:
            loss = self.criterion(pred_joints, gt_joints)
        
        return loss


class MeshReconstructionLoss(nn.Module):
    """
    网格重建损失
    支持 MSE 和 Chamfer Distance
    """
    
    def __init__(self, loss_type='mse'):
        """
        Args:
            loss_type: 'mse', 'chamfer'
        """
        super().__init__()
        self.loss_type = loss_type
        
        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'chamfer':
            # Chamfer Distance 需要单独实现
            pass
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, pred_mesh, gt_mesh, mask=None):
        """
        Args:
            pred_mesh: (B, T, 6890, 3) 预测的网格
            gt_mesh: (B, T, 6890, 3) 真实的网格
            mask: (B, T) 有效帧的mask
        Returns:
            loss: 标量
        """
        if self.loss_type == 'mse':
            if mask is not None:
                mask = mask.unsqueeze(-1).unsqueeze(-1)
                pred_mesh = pred_mesh * mask
                gt_mesh = gt_mesh * mask
                loss = self.criterion(pred_mesh, gt_mesh)
                loss = loss * (mask.numel() / (mask.sum() + 1e-8))
            else:
                loss = self.criterion(pred_mesh, gt_mesh)
            
            return loss
        
        elif self.loss_type == 'chamfer':
            return self._chamfer_distance(pred_mesh, gt_mesh, mask)
    
    def _chamfer_distance(self, pred, gt, mask=None):
        """
        简化版 Chamfer Distance
        Args:
            pred: (B, T, N, 3)
            gt: (B, T, N, 3)
        """
        B, T, N, _ = pred.shape
        
        total_loss = 0.0
        count = 0
        
        for b in range(B):
            for t in range(T):
                if mask is not None and not mask[b, t]:
                    continue
                
                # pred[b,t]: (N, 3), gt[b,t]: (N, 3)
                # 计算距离矩阵 (N, N)
                dist = torch.cdist(pred[b, t], gt[b, t], p=2)  # (N, N)
                
                # Chamfer: 每个预测点找最近的GT + 每个GT找最近的预测
                loss_pred_to_gt = dist.min(dim=1)[0].mean()
                loss_gt_to_pred = dist.min(dim=0)[0].mean()
                
                total_loss += (loss_pred_to_gt + loss_gt_to_pred)
                count += 1
        
        return total_loss / (count + 1e-8)


class ReconstructionLoss(nn.Module):
    """
    总重建损失：关节 + 网格
    """
    
    def __init__(self, joint_weight=1.0, mesh_weight=0.5,
                 joint_loss_type='mse', mesh_loss_type='mse'):
        super().__init__()
        
        self.joint_weight = joint_weight
        self.mesh_weight = mesh_weight
        
        self.joint_loss = JointReconstructionLoss(loss_type=joint_loss_type)
        self.mesh_loss = MeshReconstructionLoss(loss_type=mesh_loss_type)
    
    def forward(self, pred, gt, mask=None):
        """
        Args:
            pred: dict
                'joints': (B, T, 24, 3)
                'mesh': (B, T, 6890, 3)
            gt: dict
                'joints': (B, T, 24, 3)
                'mesh': (B, T, 6890, 3)
            mask: (B, T)
        Returns:
            loss: 标量
            loss_dict: 详细损失
        """
        loss_dict = {}
        total_loss = 0.0
        
        # 关节重建损失
        if 'joints' in pred and 'joints' in gt:
            loss_joint = self.joint_loss(pred['joints'], gt['joints'], mask)
            loss_dict['joint_recon'] = loss_joint.item()
            total_loss += self.joint_weight * loss_joint
        
        # 网格重建损失
        if 'mesh' in pred and 'mesh' in gt:
            loss_mesh = self.mesh_loss(pred['mesh'], gt['mesh'], mask)
            loss_dict['mesh_recon'] = loss_mesh.item()
            total_loss += self.mesh_weight * loss_mesh
        
        loss_dict['total_recon'] = total_loss.item()
        
        return total_loss, loss_dict


if __name__ == "__main__":
    print("=" * 60)
    print("测试重建损失")
    print("=" * 60)
    
    B, T, J, V = 4, 16, 24, 6890
    
    # 创建测试数据
    pred_joints = torch.randn(B, T, J, 3)
    gt_joints = torch.randn(B, T, J, 3)
    
    pred_mesh = torch.randn(B, T, V, 3)
    gt_mesh = torch.randn(B, T, V, 3)
    
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 10:] = False  # 第一个样本后几帧mask掉
    
    print(f"\n输入:")
    print(f"  pred_joints: {pred_joints.shape}")
    print(f"  gt_joints: {gt_joints.shape}")
    print(f"  pred_mesh: {pred_mesh.shape}")
    print(f"  gt_mesh: {gt_mesh.shape}")
    print(f"  mask: {mask.shape}, 有效帧: {mask.sum().item()}/{B*T}")
    
    # 测试关节重建损失
    print("\n1. 测试关节重建损失...")
    for loss_type in ['mse', 'l1', 'smooth_l1']:
        criterion = JointReconstructionLoss(loss_type=loss_type)
        loss = criterion(pred_joints, gt_joints, mask)
        print(f"   {loss_type:12s}: {loss.item():.6f}")
    
    # 测试网格重建损失
    print("\n2. 测试网格重建损失...")
    
    # MSE
    criterion = MeshReconstructionLoss(loss_type='mse')
    loss = criterion(pred_mesh, gt_mesh, mask)
    print(f"   MSE: {loss.item():.6f}")
    
    # Chamfer (计算慢，只用小数据测试)
    print("\n   测试Chamfer Distance (小数据)...")
    pred_small = pred_mesh[:, :2, :100, :]  # (B, 2, 100, 3)
    gt_small = gt_mesh[:, :2, :100, :]
    mask_small = mask[:, :2]
    
    criterion = MeshReconstructionLoss(loss_type='chamfer')
    loss = criterion(pred_small, gt_small, mask_small)
    print(f"   Chamfer: {loss.item():.6f}")
    
    # 测试总重建损失
    print("\n3. 测试总重建损失...")
    criterion = ReconstructionLoss(
        joint_weight=1.0,
        mesh_weight=0.5,
        joint_loss_type='mse',
        mesh_loss_type='mse'
    )
    
    pred = {'joints': pred_joints, 'mesh': pred_mesh}
    gt = {'joints': gt_joints, 'mesh': gt_mesh}
    
    loss, loss_dict = criterion(pred, gt, mask)
    print(f"   总损失: {loss.item():.6f}")
    print(f"   详细:")
    for k, v in loss_dict.items():
        print(f"     {k}: {v:.6f}")
    
    # 测试梯度
    print("\n4. 测试梯度...")
    loss.backward()
    print("   ✓ 梯度计算正常")
    
    # 测试完美重建（loss应该接近0）
    print("\n5. 测试完美重建...")
    criterion = ReconstructionLoss()
    pred_perfect = {'joints': gt_joints.clone(), 'mesh': gt_mesh.clone()}
    loss, loss_dict = criterion(pred_perfect, gt, mask)
    print(f"   完美重建损失: {loss.item():.8f} (应该接近0)")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
    print("=" * 60)
