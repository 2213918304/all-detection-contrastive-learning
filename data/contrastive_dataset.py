"""
对比学习数据集
返回 (原始样本, 增强样本, 标签) 用于对比学习训练
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from .transforms import SequenceAugmentation as DataAugmentation


class ContrastiveDataset(Dataset):
    """
    对比学习数据集
    
    每次返回同一个样本的两个版本：
    - 原始版本（或轻微增强）
    - 强增强版本
    
    用于对比学习：让两个版本的编码接近
    """
    
    def __init__(self, base_dataset, augmentation_strength='strong'):
        """
        Args:
            base_dataset: 基础数据集（HDF5Dataset）
            augmentation_strength: 'weak', 'strong'
        """
        self.base_dataset = base_dataset
        
        # 弱增强（用于原始样本）
        self.weak_augment = DataAugmentation(
            noise_std=0.01,
            rotation_range=5,
            scale_range=(0.95, 1.05),
            use_temporal_jitter=False
        )
        
        # 强增强（用于增强样本）
        self.strong_augment = DataAugmentation(
            noise_std=0.02,
            rotation_range=15,
            scale_range=(0.9, 1.1),
            use_temporal_jitter=True,
            horizontal_flip=True
        )
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        """
        返回: (原始样本, 增强样本, 标签)
        
        原始样本: (joints, mesh)
        增强样本: (joints_aug, mesh_aug)
        标签: action_label
        """
        # 获取基础数据
        joints, mesh, label = self.base_dataset[idx]
        # joints: (T, 24, 3)
        # mesh: (T, 6890, 3)
        # label: int
        
        # 创建两个版本
        # 版本1: 弱增强（作为"原始"）
        joints_v1, mesh_v1 = self.weak_augment(joints.clone(), mesh.clone())
        
        # 版本2: 强增强（作为"增强"）
        joints_v2, mesh_v2 = self.strong_augment(joints.clone(), mesh.clone())
        
        return (joints_v1, mesh_v1), (joints_v2, mesh_v2), label


class ContrastiveBatchCollator:
    """
    对比学习的batch整理器
    
    输入: [(原始1, 增强1, label1), (原始2, 增强2, label2), ...]
    输出: 整理成batch tensor
    """
    
    def __call__(self, batch):
        """
        Args:
            batch: list of ((joints_v1, mesh_v1), (joints_v2, mesh_v2), label)
        
        Returns:
            original_batch: (joints, mesh)
            augmented_batch: (joints_aug, mesh_aug)
            labels: tensor
        """
        # 分离原始和增强
        originals = [item[0] for item in batch]
        augmenteds = [item[1] for item in batch]
        labels = [item[2] for item in batch]
        
        # 整理原始样本
        joints_orig = torch.stack([x[0] for x in originals])
        mesh_orig = torch.stack([x[1] for x in originals])
        
        # 整理增强样本
        joints_aug = torch.stack([x[0] for x in augmenteds])
        mesh_aug = torch.stack([x[1] for x in augmenteds])
        
        # 整理标签
        labels = torch.tensor(labels, dtype=torch.long)
        
        return (joints_orig, mesh_orig), (joints_aug, mesh_aug), labels


class DualViewDataset(Dataset):
    """
    双视角数据集（另一种对比学习方式）
    
    对每个样本生成两个不同的增强视角
    用于更强的对比学习约束
    """
    
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        
        # 两个不同的增强器
        self.augment_1 = DataAugmentation(
            noise_std=0.015,
            rotation_range=10,
            scale_range=(0.92, 1.08)
        )
        
        self.augment_2 = DataAugmentation(
            noise_std=0.02,
            rotation_range=15,
            scale_range=(0.9, 1.1),
            horizontal_flip=True
        )
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        joints, mesh, label = self.base_dataset[idx]
        
        # 生成两个视角
        view1 = self.augment_1(joints.clone(), mesh.clone())
        view2 = self.augment_2(joints.clone(), mesh.clone())
        
        return view1, view2, label


def create_contrastive_dataloader(dataset, batch_size, num_workers=4, 
                                  shuffle=True, pin_memory=True):
    """
    创建对比学习数据加载器
    
    Args:
        dataset: ContrastiveDataset
        batch_size: int
        num_workers: int
        shuffle: bool
        pin_memory: bool
    
    Returns:
        DataLoader
    """
    from torch.utils.data import DataLoader
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=ContrastiveBatchCollator(),
        drop_last=True  # 对比学习需要完整batch
    )
    
    return dataloader


if __name__ == "__main__":
    print("=" * 60)
    print("测试对比学习数据集")
    print("=" * 60)
    
    # 创建测试数据
    from .dataset import HDF5Dataset
    
    # 假设有HDF5数据集
    try:
        base_dataset = HDF5Dataset(
            hdf5_dir='../features',
            subjects=['S1'],
            seq_length=16,
            stride=8,
            split='train'
        )
        
        print(f"\n基础数据集大小: {len(base_dataset)}")
        
        # 创建对比学习数据集
        contrastive_dataset = ContrastiveDataset(base_dataset)
        
        print(f"对比学习数据集大小: {len(contrastive_dataset)}")
        
        # 测试单个样本
        print("\n测试单个样本...")
        (joints_v1, mesh_v1), (joints_v2, mesh_v2), label = contrastive_dataset[0]
        
        print(f"  原始版本:")
        print(f"    joints: {joints_v1.shape}")
        print(f"    mesh: {mesh_v1.shape}")
        print(f"  增强版本:")
        print(f"    joints: {joints_v2.shape}")
        print(f"    mesh: {mesh_v2.shape}")
        print(f"  标签: {label}")
        
        # 检查是否真的不同
        diff_joints = torch.abs(joints_v1 - joints_v2).mean()
        diff_mesh = torch.abs(mesh_v1 - mesh_v2).mean()
        print(f"\n  两个版本的差异:")
        print(f"    关节平均差异: {diff_joints:.4f}")
        print(f"    网格平均差异: {diff_mesh:.4f}")
        
        # 测试DataLoader
        print("\n测试DataLoader...")
        dataloader = create_contrastive_dataloader(
            contrastive_dataset,
            batch_size=4,
            num_workers=0,
            shuffle=True
        )
        
        for batch_idx, ((joints_orig, mesh_orig), 
                       (joints_aug, mesh_aug), 
                       labels) in enumerate(dataloader):
            print(f"\nBatch {batch_idx}:")
            print(f"  原始样本:")
            print(f"    joints: {joints_orig.shape}")  # (4, 16, 24, 3)
            print(f"    mesh: {mesh_orig.shape}")      # (4, 16, 6890, 3)
            print(f"  增强样本:")
            print(f"    joints: {joints_aug.shape}")
            print(f"    mesh: {mesh_aug.shape}")
            print(f"  标签: {labels.shape}, {labels}")
            
            if batch_idx >= 1:
                break
        
        print("\n" + "=" * 60)
        print("测试完成! ✓")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n注意: 需要先准备HDF5数据才能完整测试")
        print(f"错误: {e}")
        print("\n基础功能测试...")
        
        # 创建模拟数据
        class MockDataset:
            def __len__(self):
                return 10
            
            def __getitem__(self, idx):
                joints = torch.randn(16, 24, 3)
                mesh = torch.randn(16, 6890, 3)
                label = idx % 2
                return joints, mesh, label
        
        mock_dataset = MockDataset()
        contrastive_dataset = ContrastiveDataset(mock_dataset)
        
        (j1, m1), (j2, m2), label = contrastive_dataset[0]
        print(f"✓ 创建对比样本成功")
        print(f"  j1: {j1.shape}, j2: {j2.shape}")
        print(f"  差异: {torch.abs(j1 - j2).mean():.4f}")
        
        dataloader = create_contrastive_dataloader(
            contrastive_dataset,
            batch_size=4,
            num_workers=0
        )
        
        batch = next(iter(dataloader))
        print(f"✓ DataLoader创建成功")
        print(f"  Batch大小: {batch[0][0].shape[0]}")
        
        print("\n基础功能测试通过! ✓")
