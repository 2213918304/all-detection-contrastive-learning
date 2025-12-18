"""
四分支对比学习数据集
实现老师设计的4行对比学习架构：

第一行：同一人 + 平移旋转增广 → 两者接近约束
第二行：Batch中另一个人 → 两者拉远约束  
第三行：不同模态对齐（图像特征 vs 骨架特征）→ 两者接近约束
第四行：动作变化增广 → 两者接近约束
"""

import torch
from torch.utils.data import Dataset
import numpy as np


class FourBranchDataset(Dataset):
    """
    四分支对比学习数据集
    
    返回:
    - orig: 原始样本
    - aug_spatial: 平移旋转增广（第一行）
    - neg: 负样本/另一个人（第二行）
    - aug_action: 动作变化增广（第四行）
    
    注：第三行（多模态对齐）在模型内部处理，因为需要分别用joints和mesh
    """
    
    def __init__(self, base_dataset, 
                 translation_std=0.05,
                 rotation_degree=15.0,
                 action_noise_std=0.02):
        """
        Args:
            base_dataset: 基础数据集（HDF5Dataset）
            translation_std: 平移标准差（米为单位，人体尺度约1.7m）
            rotation_degree: 旋转角度范围（度，±rotation_degree）
            action_noise_std: 动作变化噪声标准差
        """
        self.base_dataset = base_dataset
        self.translation_std = translation_std
        self.rotation_degree = rotation_degree
        self.action_noise_std = action_noise_std
        
    def __len__(self):
        return len(self.base_dataset)
    
    def spatial_augment(self, joints, mesh):
        """
        第一行：平移旋转增广（3D空间增广）
        同一人的不同视角，应该在隐空间接近
        
        老师说：图像只能在平面上旋转，但骨架可以在3D空间任意旋转
        这就是"解纠缠"的意义 - 骨架增广比图像增广更灵活
        """
        # 随机平移（单位：米，人体尺度约1.7m）
        translation = torch.randn(1, 1, 3) * self.translation_std
        joints_aug = joints + translation
        mesh_aug = mesh + translation
        
        # 随机旋转（角度单位：度）
        # 老师说要用具体角度，比如±15度
        angle_deg = torch.randn(1) * self.rotation_degree  # ±15度
        angle_rad = angle_deg * np.pi / 180.0  # 转弧度
        
        # 3D旋转：可以绕任意轴旋转（比图像增广更灵活）
        # 这里绕Y轴旋转（垂直轴）
        cos_a, sin_a = torch.cos(angle_rad), torch.sin(angle_rad)
        rotation_y = torch.tensor([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ]).float().squeeze()
        
        # 可选：也绕X轴小角度旋转（模拟俯仰）
        angle_x_deg = torch.randn(1) * (self.rotation_degree * 0.3)  # 更小的俯仰角
        angle_x_rad = angle_x_deg * np.pi / 180.0
        cos_x, sin_x = torch.cos(angle_x_rad), torch.sin(angle_x_rad)
        rotation_x = torch.tensor([
            [1, 0, 0],
            [0, cos_x, -sin_x],
            [0, sin_x, cos_x]
        ]).float().squeeze()
        
        # 组合旋转
        rotation = torch.mm(rotation_y, rotation_x)
        
        # 应用旋转
        joints_aug = torch.einsum('tvc,cd->tvd', joints_aug, rotation)
        mesh_aug = torch.einsum('tvc,cd->tvd', mesh_aug, rotation)
        
        return joints_aug, mesh_aug
    
    def action_augment(self, joints, mesh):
        """
        第四行：动作变化增广
        模拟动作的微小变化，应该在隐空间接近
        
        包括：
        - 时序扰动（帧顺序微调）
        - 关节位置微调（小幅度噪声）
        - 速度变化
        """
        T = joints.shape[0]
        
        # 1. 时序扰动：随机交换相邻帧
        joints_aug = joints.clone()
        mesh_aug = mesh.clone()
        
        num_swaps = np.random.randint(1, 4)  # 1-3次交换
        for _ in range(num_swaps):
            idx = np.random.randint(0, T - 1)
            # 交换相邻帧
            joints_aug[idx], joints_aug[idx + 1] = joints_aug[idx + 1].clone(), joints_aug[idx].clone()
            mesh_aug[idx], mesh_aug[idx + 1] = mesh_aug[idx + 1].clone(), mesh_aug[idx].clone()
        
        # 2. 添加关节位置噪声（模拟动作微变化）
        # 噪声标准差要小，否则会变成"不同动作"
        joint_noise = torch.randn_like(joints_aug) * self.action_noise_std
        joints_aug = joints_aug + joint_noise
        
        # 3. 网格跟随关节变化（添加更小的噪声）
        mesh_noise = torch.randn_like(mesh_aug) * (self.action_noise_std * 0.5)
        mesh_aug = mesh_aug + mesh_noise
        
        # 4. 可选：速度变化（通过重采样模拟）
        if np.random.random() > 0.5:
            # 随机选择加速或减速（±20%）
            speed_factor = np.random.uniform(0.8, 1.2)
            if speed_factor != 1.0:
                indices = torch.linspace(0, T - 1, T)
                new_indices = torch.clamp(indices * speed_factor, 0, T - 1).long()
                joints_aug = joints_aug[new_indices]
                mesh_aug = mesh_aug[new_indices]
        
        return joints_aug, mesh_aug
    
    def __getitem__(self, idx):
        """
        返回四分支数据
        """
        # 获取原始样本
        sample_orig = self.base_dataset[idx]
        joints_orig = sample_orig['joints']
        mesh_orig = sample_orig['mesh']
        label_orig = sample_orig['label'].item() if torch.is_tensor(sample_orig['label']) else sample_orig['label']
        
        # 第一行：平移旋转增广
        joints_spatial, mesh_spatial = self.spatial_augment(
            joints_orig.clone(), mesh_orig.clone()
        )
        
        # 第二行：负样本（batch中另一个人）
        neg_idx = (idx + np.random.randint(1, len(self.base_dataset))) % len(self.base_dataset)
        sample_neg = self.base_dataset[neg_idx]
        joints_neg = sample_neg['joints']
        mesh_neg = sample_neg['mesh']
        label_neg = sample_neg['label'].item() if torch.is_tensor(sample_neg['label']) else sample_neg['label']
        
        # 第四行：动作变化增广
        joints_action, mesh_action = self.action_augment(
            joints_orig.clone(), mesh_orig.clone()
        )
        
        return {
            'orig': {
                'joints': joints_orig,
                'mesh': mesh_orig,
                'label': label_orig
            },
            'spatial_aug': {  # 第一行
                'joints': joints_spatial,
                'mesh': mesh_spatial,
                'label': label_orig  # 标签和原始一样
            },
            'neg': {  # 第二行
                'joints': joints_neg,
                'mesh': mesh_neg,
                'label': label_neg
            },
            'action_aug': {  # 第四行
                'joints': joints_action,
                'mesh': mesh_action,
                'label': label_orig  # 标签和原始一样
            }
        }


def four_branch_collate_fn(batch):
    """四分支数据的collate函数"""
    
    def stack_branch(branch_name):
        joints = torch.stack([item[branch_name]['joints'] for item in batch])
        mesh = torch.stack([item[branch_name]['mesh'] for item in batch])
        labels = torch.tensor([item[branch_name]['label'] for item in batch])
        return {'joints': joints, 'mesh': mesh, 'label': labels}
    
    return {
        'orig': stack_branch('orig'),
        'spatial_aug': stack_branch('spatial_aug'),
        'neg': stack_branch('neg'),
        'action_aug': stack_branch('action_aug')
    }


if __name__ == "__main__":
    print("=" * 60)
    print("测试四分支对比学习数据集")
    print("=" * 60)
    
    # 创建模拟数据集
    class MockDataset:
        def __len__(self):
            return 100
        
        def __getitem__(self, idx):
            return {
                'joints': torch.randn(16, 24, 3),
                'mesh': torch.randn(16, 6890, 3),
                'label': torch.tensor([idx % 15])
            }
    
    mock_dataset = MockDataset()
    four_branch_dataset = FourBranchDataset(mock_dataset)
    
    print(f"\n数据集大小: {len(four_branch_dataset)}")
    
    # 测试单个样本
    sample = four_branch_dataset[0]
    print("\n单个样本结构:")
    for key in sample:
        print(f"  {key}:")
        print(f"    joints: {sample[key]['joints'].shape}")
        print(f"    mesh: {sample[key]['mesh'].shape}")
        print(f"    label: {sample[key]['label']}")
    
    # 测试DataLoader
    from torch.utils.data import DataLoader
    
    loader = DataLoader(
        four_branch_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=four_branch_collate_fn,
        drop_last=True
    )
    
    batch = next(iter(loader))
    print("\nBatch结构:")
    for key in batch:
        print(f"  {key}:")
        print(f"    joints: {batch[key]['joints'].shape}")
        print(f"    mesh: {batch[key]['mesh'].shape}")
        print(f"    label: {batch[key]['label'].shape}")
    
    # 验证增广效果
    print("\n增广效果验证:")
    orig_joints = batch['orig']['joints'][0]
    spatial_joints = batch['spatial_aug']['joints'][0]
    action_joints = batch['action_aug']['joints'][0]
    neg_joints = batch['neg']['joints'][0]
    
    print(f"  原始 vs 平移旋转增广 差异: {(orig_joints - spatial_joints).abs().mean():.4f}")
    print(f"  原始 vs 动作变化增广 差异: {(orig_joints - action_joints).abs().mean():.4f}")
    print(f"  原始 vs 负样本 差异: {(orig_joints - neg_joints).abs().mean():.4f}")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
    print("=" * 60)
