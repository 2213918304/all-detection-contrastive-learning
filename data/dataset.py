"""
数据集类
加载预提取的I2L-MeshNet特征（关节坐标和网格顶点）
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import h5py
import pickle
from tqdm import tqdm


class ActionRecognitionDataset(Dataset):
    """
    行为识别数据集
    
    特征格式（HDF5）:
    features_S1.h5/
        ├─ video_001/
        │   ├─ joints: (T, 24, 3)
        │   ├─ mesh: (T, 6890, 3)
        │   ├─ action_label: int
        │   └─ subject_id: str
        └─ ...
    """
    
    def __init__(self, feature_dir, subjects, seq_length=16, stride=8, 
                 split='train', transform=None):
        """
        Args:
            feature_dir: 特征文件目录
            subjects: Subject列表，如['S1', 'S5', 'S6']
            seq_length: 序列长度（帧数）
            stride: 采样步长
            split: 'train' or 'test'
            transform: 数据增强
        """
        self.feature_dir = feature_dir
        self.subjects = subjects
        self.seq_length = seq_length
        self.stride = stride
        self.split = split
        self.transform = transform
        
        # 加载所有样本
        self.samples = []
        self._load_samples()
        
        print(f"[{split}] 加载了 {len(self.samples)} 个样本")
    
    def _load_samples(self):
        """加载所有样本的元信息"""
        for subject in self.subjects:
            feature_file = os.path.join(self.feature_dir, f'features_{subject}.h5')
            
            if not os.path.exists(feature_file):
                print(f"警告: {feature_file} 不存在")
                continue
            
            with h5py.File(feature_file, 'r') as f:
                for video_id in tqdm(f.keys(), desc=f'加载 {subject}'):
                    video_group = f[video_id]
                    
                    # 获取帧数
                    num_frames = video_group['joints'].shape[0]
                    # action_label 存储在 attrs 中
                    action_label = int(video_group.attrs.get('action_label', 0))
                    
                    # 滑动窗口采样
                    for start_idx in range(0, num_frames - self.seq_length + 1, self.stride):
                        self.samples.append({
                            'subject': subject,
                            'video_id': video_id,
                            'start_idx': start_idx,
                            'end_idx': start_idx + self.seq_length,
                            'action_label': action_label,
                            'feature_file': feature_file
                        })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Returns:
            sample: dict
                - joints: (T, 24, 3)
                - mesh: (T, 6890, 3)
                - label: int
                - mask: (T,) bool
        """
        sample_info = self.samples[idx]
        
        # 从HDF5文件加载特征
        with h5py.File(sample_info['feature_file'], 'r') as f:
            video_group = f[sample_info['video_id']]
            
            # 提取序列片段
            start = sample_info['start_idx']
            end = sample_info['end_idx']
            
            joints = video_group['joints'][start:end]  # (T, 24, 3)
            mesh = video_group['mesh'][start:end]      # (T, 6890, 3)
        
        # 转换为tensor
        joints = torch.FloatTensor(joints)
        mesh = torch.FloatTensor(mesh)
        label = torch.LongTensor([sample_info['action_label']])
        
        # 创建mask（全为True，表示所有帧都有效）
        mask = torch.ones(self.seq_length, dtype=torch.bool)
        
        # 数据增强
        if self.transform is not None:
            joints, mesh = self.transform(joints, mesh)
        
        return {
            'joints': joints,      # (T, 24, 3)
            'mesh': mesh,          # (T, 6890, 3)
            'label': label,        # (1,)
            'mask': mask,          # (T,)
            'video_id': sample_info['video_id'],
            'subject': sample_info['subject']
        }


class ActionRecognitionDatasetRAM(Dataset):
    """
    将所有特征加载到内存的数据集（适用于特征文件不大的情况）
    更快的训练速度，但需要更多内存
    """
    
    def __init__(self, feature_dir, subjects, seq_length=16, stride=8,
                 split='train', transform=None):
        self.seq_length = seq_length
        self.stride = stride
        self.split = split
        self.transform = transform
        
        # 将所有数据加载到内存
        self.data = []
        self._load_all_data(feature_dir, subjects)
        
        print(f"[{split}] 加载了 {len(self.data)} 个样本到内存")
    
    def _load_all_data(self, feature_dir, subjects):
        """将所有数据加载到内存"""
        for subject in subjects:
            feature_file = os.path.join(feature_dir, f'features_{subject}.h5')
            
            if not os.path.exists(feature_file):
                continue
            
            with h5py.File(feature_file, 'r') as f:
                for video_id in tqdm(f.keys(), desc=f'加载 {subject} 到内存'):
                    video_group = f[video_id]
                    
                    joints_full = video_group['joints'][:]
                    mesh_full = video_group['mesh'][:]
                    action_label = int(video_group['action_label'][()])
                    
                    num_frames = joints_full.shape[0]
                    
                    # 滑动窗口
                    for start_idx in range(0, num_frames - self.seq_length + 1, self.stride):
                        end_idx = start_idx + self.seq_length
                        
                        self.data.append({
                            'joints': joints_full[start_idx:end_idx],
                            'mesh': mesh_full[start_idx:end_idx],
                            'label': action_label,
                            'video_id': video_id,
                            'subject': subject
                        })
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        joints = torch.FloatTensor(item['joints'])
        mesh = torch.FloatTensor(item['mesh'])
        label = torch.LongTensor([item['label']])
        mask = torch.ones(self.seq_length, dtype=torch.bool)
        
        if self.transform is not None:
            joints, mesh = self.transform(joints, mesh)
        
        return {
            'joints': joints,
            'mesh': mesh,
            'label': label,
            'mask': mask,
            'video_id': item['video_id'],
            'subject': item['subject']
        }


def collate_fn(batch):
    """
    自定义collate函数，处理不同长度的序列
    """
    joints = torch.stack([item['joints'] for item in batch])
    mesh = torch.stack([item['mesh'] for item in batch])
    labels = torch.cat([item['label'] for item in batch])
    masks = torch.stack([item['mask'] for item in batch])
    
    return {
        'joints': joints,    # (B, T, 24, 3)
        'mesh': mesh,        # (B, T, 6890, 3)
        'label': labels,     # (B,)
        'mask': masks,       # (B, T)
    }


# 别名，用于兼容不同的导入方式
HDF5Dataset = ActionRecognitionDataset


if __name__ == '__main__':
    # 测试数据集
    print("测试数据集加载...")
    
    # 模拟配置
    feature_dir = '../features'
    train_subjects = ['S1', 'S5']
    
    # 如果特征文件不存在，创建示例数据
    if not os.path.exists(feature_dir):
        os.makedirs(feature_dir)
        print("创建示例特征文件...")
        
        for subject in train_subjects:
            feature_file = os.path.join(feature_dir, f'features_{subject}.h5')
            with h5py.File(feature_file, 'w') as f:
                for i in range(2):  # 每个subject 2个视频
                    video_id = f'video_{i:03d}'
                    grp = f.create_group(video_id)
                    
                    # 创建随机数据
                    num_frames = np.random.randint(50, 100)
                    grp.create_dataset('joints', data=np.random.randn(num_frames, 24, 3))
                    grp.create_dataset('mesh', data=np.random.randn(num_frames, 6890, 3))
                    grp.create_dataset('action_label', data=np.random.randint(0, 15))
            
            print(f"创建了 {feature_file}")
    
    # 创建数据集
    dataset = ActionRecognitionDataset(
        feature_dir=feature_dir,
        subjects=train_subjects,
        seq_length=16,
        stride=8,
        split='train'
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    # 测试加载一个样本
    sample = dataset[0]
    print("\n样本信息:")
    print(f"  joints shape: {sample['joints'].shape}")
    print(f"  mesh shape: {sample['mesh'].shape}")
    print(f"  label: {sample['label'].item()}")
    print(f"  mask shape: {sample['mask'].shape}")
    print(f"  video_id: {sample['video_id']}")
    print(f"  subject: {sample['subject']}")
    
    # 测试DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    batch = next(iter(loader))
    print("\nBatch信息:")
    print(f"  joints shape: {batch['joints'].shape}")  # (4, 16, 24, 3)
    print(f"  mesh shape: {batch['mesh'].shape}")      # (4, 16, 6890, 3)
    print(f"  label shape: {batch['label'].shape}")    # (4,)
    print(f"  mask shape: {batch['mask'].shape}")      # (4, 16)
    
    print("\n数据集测试完成! ✓")
