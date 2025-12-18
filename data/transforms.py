"""
数据增强模块
对时序特征进行增强，提高模型泛化能力
"""

import torch
import numpy as np


class SequenceAugmentation:
    """时序数据增强"""
    
    def __init__(self, noise_std=0.01, temporal_jitter=True, 
                 spatial_rotation=False, random_scale=False):
        """
        Args:
            noise_std: 高斯噪声标准差
            temporal_jitter: 是否进行时序抖动
            spatial_rotation: 是否进行空间旋转
            random_scale: 是否进行随机缩放
        """
        self.noise_std = noise_std
        self.temporal_jitter = temporal_jitter
        self.spatial_rotation = spatial_rotation
        self.random_scale = random_scale
    
    def __call__(self, joints, mesh):
        """
        Args:
            joints: (T, 24, 3)
            mesh: (T, 6890, 3)
        Returns:
            joints_aug, mesh_aug
        """
        # 1. 添加高斯噪声
        if self.noise_std > 0:
            joints = self._add_noise(joints, self.noise_std)
            mesh = self._add_noise(mesh, self.noise_std)
        
        # 2. 时序抖动（随机丢弃/重复某些帧）
        if self.temporal_jitter and torch.rand(1).item() > 0.5:
            joints, mesh = self._temporal_jitter(joints, mesh)
        
        # 3. 空间旋转（绕Y轴旋转）
        if self.spatial_rotation and torch.rand(1).item() > 0.5:
            angle = (torch.rand(1).item() - 0.5) * 30  # -15° to 15°
            joints = self._rotate_y(joints, angle)
            mesh = self._rotate_y(mesh, angle)
        
        # 4. 随机缩放
        if self.random_scale and torch.rand(1).item() > 0.5:
            scale = 0.9 + torch.rand(1).item() * 0.2  # 0.9 to 1.1
            joints = joints * scale
            mesh = mesh * scale
        
        return joints, mesh
    
    @staticmethod
    def _add_noise(data, std):
        """添加高斯噪声"""
        noise = torch.randn_like(data) * std
        return data + noise
    
    @staticmethod
    def _temporal_jitter(joints, mesh, max_jitter=2):
        """时序抖动"""
        T = joints.shape[0]
        
        # 随机选择几个帧进行操作
        num_jitter = np.random.randint(0, max_jitter + 1)
        
        for _ in range(num_jitter):
            if torch.rand(1).item() > 0.5:
                # 随机重复一帧
                idx = np.random.randint(0, T - 1)
                joints = torch.cat([joints[:idx+1], joints[idx:idx+1], joints[idx+1:]], dim=0)
                mesh = torch.cat([mesh[:idx+1], mesh[idx:idx+1], mesh[idx+1:]], dim=0)
            else:
                # 随机丢弃一帧
                if T > 10:  # 确保不会丢弃太多
                    idx = np.random.randint(0, T)
                    joints = torch.cat([joints[:idx], joints[idx+1:]], dim=0)
                    mesh = torch.cat([mesh[:idx], mesh[idx+1:]], dim=0)
                    T -= 1
        
        # 确保长度一致（裁剪或padding）
        target_length = joints.shape[0]
        if len(joints) > target_length:
            joints = joints[:target_length]
            mesh = mesh[:target_length]
        elif len(joints) < target_length:
            pad_length = target_length - len(joints)
            joints = torch.cat([joints, joints[-1:].repeat(pad_length, 1, 1)], dim=0)
            mesh = torch.cat([mesh, mesh[-1:].repeat(pad_length, 1, 1)], dim=0)
        
        return joints, mesh
    
    @staticmethod
    def _rotate_y(data, angle_deg):
        """绕Y轴旋转"""
        angle = np.deg2rad(angle_deg)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        
        # 旋转矩阵（绕Y轴）
        rotation_matrix = torch.tensor([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ], dtype=data.dtype)
        
        # data: (T, N, 3) -> (T, 3, N) -> rotate -> (T, N, 3)
        T, N, _ = data.shape
        data_flat = data.reshape(-1, 3)  # (T*N, 3)
        data_rotated = torch.matmul(data_flat, rotation_matrix.T)
        return data_rotated.reshape(T, N, 3)


class SequenceNormalization:
    """序列归一化"""
    
    def __init__(self, method='zero_center'):
        """
        Args:
            method: 'zero_center', 'min_max', 'standard'
        """
        self.method = method
    
    def __call__(self, joints, mesh):
        """
        对关节和网格进行归一化
        """
        if self.method == 'zero_center':
            # 以骨盆（第0个关节）为中心
            joints = joints - joints[:, 0:1, :]  # (T, 24, 3)
            mesh = mesh - joints[:, 0:1, :]
        
        elif self.method == 'min_max':
            # 归一化到[0, 1]
            joints_min = joints.min(dim=0, keepdim=True)[0].min(dim=1, keepdim=True)[0]
            joints_max = joints.max(dim=0, keepdim=True)[0].max(dim=1, keepdim=True)[0]
            joints = (joints - joints_min) / (joints_max - joints_min + 1e-8)
            
            mesh_min = mesh.min(dim=0, keepdim=True)[0].min(dim=1, keepdim=True)[0]
            mesh_max = mesh.max(dim=0, keepdim=True)[0].max(dim=1, keepdim=True)[0]
            mesh = (mesh - mesh_min) / (mesh_max - mesh_min + 1e-8)
        
        elif self.method == 'standard':
            # 标准化（均值0，方差1）
            joints_mean = joints.mean(dim=(0, 1), keepdim=True)
            joints_std = joints.std(dim=(0, 1), keepdim=True)
            joints = (joints - joints_mean) / (joints_std + 1e-8)
            
            mesh_mean = mesh.mean(dim=(0, 1), keepdim=True)
            mesh_std = mesh.std(dim=(0, 1), keepdim=True)
            mesh = (mesh - mesh_mean) / (mesh_std + 1e-8)
        
        return joints, mesh


class Compose:
    """组合多个transforms"""
    
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, joints, mesh):
        for t in self.transforms:
            joints, mesh = t(joints, mesh)
        return joints, mesh


if __name__ == '__main__':
    # 测试数据增强
    print("测试数据增强...")
    
    # 创建示例数据
    joints = torch.randn(16, 24, 3)  # (T, 24, 3)
    mesh = torch.randn(16, 6890, 3)  # (T, 6890, 3)
    
    print(f"原始 joints shape: {joints.shape}")
    print(f"原始 mesh shape: {mesh.shape}")
    print(f"原始 joints 范围: [{joints.min():.3f}, {joints.max():.3f}]")
    
    # 测试增强
    aug = SequenceAugmentation(
        noise_std=0.01,
        temporal_jitter=True,
        spatial_rotation=True,
        random_scale=True
    )
    
    joints_aug, mesh_aug = aug(joints.clone(), mesh.clone())
    
    print(f"\n增强后 joints shape: {joints_aug.shape}")
    print(f"增强后 mesh shape: {mesh_aug.shape}")
    print(f"增强后 joints 范围: [{joints_aug.min():.3f}, {joints_aug.max():.3f}]")
    
    # 测试归一化
    norm = SequenceNormalization(method='zero_center')
    joints_norm, mesh_norm = norm(joints_aug, mesh_aug)
    
    print(f"\n归一化后 joints 第0帧第0个关节: {joints_norm[0, 0]}")
    print("（应该接近[0, 0, 0]）")
    
    # 测试组合
    print("\n测试组合transforms...")
    composed = Compose([
        SequenceAugmentation(noise_std=0.01),
        SequenceNormalization(method='zero_center')
    ])
    
    joints_final, mesh_final = composed(joints, mesh)
    print(f"最终 joints shape: {joints_final.shape}")
    print(f"最终 mesh shape: {mesh_final.shape}")
    
    print("\n数据增强测试完成! ✓")
