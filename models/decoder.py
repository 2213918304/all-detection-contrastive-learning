"""
姿态解码器模块
从隐空间重建关节坐标和网格顶点
"""

import torch
import torch.nn as nn


class JointDecoder(nn.Module):
    """
    关节解码器：隐空间 → 关节坐标
    输入: (B, latent_dim)
    输出: (B, T, 24, 3)
    """
    
    def __init__(self, latent_dim=256, seq_length=16, num_joints=24, hidden_dim=512):
        super().__init__()
        self.seq_length = seq_length
        self.num_joints = num_joints
        
        # 从隐空间展开到序列
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # LSTM解码器（生成时序序列）
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )
        
        # 输出层：每一帧的关节坐标
        self.fc_out = nn.Linear(hidden_dim // 2, num_joints * 3)
        
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, latent):
        """
        Args:
            latent: (B, latent_dim) 隐空间表示
        Returns:
            joints: (B, T, 24, 3) 重建的关节坐标
        """
        B = latent.size(0)
        
        # 扩展隐空间特征
        x = self.relu(self.fc1(latent))  # (B, hidden_dim)
        x = self.dropout(x)
        x = self.relu(self.fc2(x))  # (B, hidden_dim)
        x = self.dropout(x)
        
        # 复制成时序输入
        x = x.unsqueeze(1).repeat(1, self.seq_length, 1)  # (B, T, hidden_dim)
        
        # LSTM解码
        x, _ = self.lstm(x)  # (B, T, hidden_dim//2)
        
        # 生成关节坐标
        x = self.fc_out(x)  # (B, T, 24*3)
        
        # Reshape
        joints = x.view(B, self.seq_length, self.num_joints, 3)
        
        return joints


class MeshDecoder(nn.Module):
    """
    网格解码器：隐空间 → 网格顶点
    输入: (B, latent_dim)
    输出: (B, T, 6890, 3)
    
    注意：6890个顶点太多，使用分层解码
    """
    
    def __init__(self, latent_dim=256, seq_length=16, num_vertices=6890, hidden_dim=512):
        super().__init__()
        self.seq_length = seq_length
        self.num_vertices = num_vertices
        
        # 第一阶段：生成粗糙网格（只用关键顶点）
        self.num_key_vertices = 256  # 降采样到256个关键点
        
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # LSTM解码
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )
        
        # 生成关键顶点
        self.fc_key = nn.Linear(hidden_dim // 2, self.num_key_vertices * 3)
        
        # 第二阶段：上采样到完整网格
        self.upsampler = nn.Sequential(
            nn.Linear(self.num_key_vertices * 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_vertices * 3)
        )
        
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, latent):
        """
        Args:
            latent: (B, latent_dim)
        Returns:
            mesh: (B, T, 6890, 3) 重建的网格顶点
        """
        B = latent.size(0)
        
        # 扩展特征
        x = self.relu(self.fc1(latent))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        
        # 时序复制
        x = x.unsqueeze(1).repeat(1, self.seq_length, 1)  # (B, T, hidden_dim)
        
        # LSTM解码
        x, _ = self.lstm(x)  # (B, T, hidden_dim//2)
        
        # 生成关键顶点
        key_vertices = self.fc_key(x)  # (B, T, 256*3)
        
        # 上采样到完整网格
        mesh = []
        for t in range(self.seq_length):
            frame = self.upsampler(key_vertices[:, t, :])  # (B, 6890*3)
            mesh.append(frame)
        
        mesh = torch.stack(mesh, dim=1)  # (B, T, 6890*3)
        mesh = mesh.view(B, self.seq_length, self.num_vertices, 3)
        
        return mesh


class PoseDecoder(nn.Module):
    """
    完整姿态解码器：同时重建关节和网格
    """
    
    def __init__(self, latent_dim=256, seq_length=16, 
                 reconstruct_joints=True, reconstruct_mesh=True):
        super().__init__()
        
        self.reconstruct_joints = reconstruct_joints
        self.reconstruct_mesh = reconstruct_mesh
        
        if reconstruct_joints:
            self.joint_decoder = JointDecoder(
                latent_dim=latent_dim,
                seq_length=seq_length
            )
        
        if reconstruct_mesh:
            self.mesh_decoder = MeshDecoder(
                latent_dim=latent_dim,
                seq_length=seq_length
            )
    
    def forward(self, latent):
        """
        Args:
            latent: (B, latent_dim)
        Returns:
            outputs: dict
                'joints': (B, T, 24, 3) if reconstruct_joints
                'mesh': (B, T, 6890, 3) if reconstruct_mesh
        """
        outputs = {}
        
        if self.reconstruct_joints:
            outputs['joints'] = self.joint_decoder(latent)
        
        if self.reconstruct_mesh:
            outputs['mesh'] = self.mesh_decoder(latent)
        
        return outputs


if __name__ == "__main__":
    print("=" * 60)
    print("测试姿态解码器")
    print("=" * 60)
    
    batch_size = 4
    latent_dim = 256
    seq_length = 16
    
    # 创建隐空间输入
    latent = torch.randn(batch_size, latent_dim)
    print(f"\n输入隐空间: {latent.shape}")
    
    # 测试关节解码器
    print("\n1. 测试关节解码器...")
    joint_decoder = JointDecoder(latent_dim=latent_dim, seq_length=seq_length)
    joints = joint_decoder(latent)
    print(f"   输出关节: {joints.shape}")
    print(f"   关节范围: [{joints.min():.2f}, {joints.max():.2f}]")
    
    # 测试网格解码器
    print("\n2. 测试网格解码器...")
    mesh_decoder = MeshDecoder(latent_dim=latent_dim, seq_length=seq_length)
    mesh = mesh_decoder(latent)
    print(f"   输出网格: {mesh.shape}")
    print(f"   网格范围: [{mesh.min():.2f}, {mesh.max():.2f}]")
    
    # 测试完整解码器
    print("\n3. 测试完整解码器...")
    decoder = PoseDecoder(
        latent_dim=latent_dim,
        seq_length=seq_length,
        reconstruct_joints=True,
        reconstruct_mesh=True
    )
    
    outputs = decoder(latent)
    print(f"   关节: {outputs['joints'].shape}")
    print(f"   网格: {outputs['mesh'].shape}")
    
    # 测试梯度
    print("\n4. 测试梯度...")
    loss = outputs['joints'].mean() + outputs['mesh'].mean()
    loss.backward()
    print("   ✓ 梯度计算正常")
    
    # 参数量
    total_params = sum(p.numel() for p in decoder.parameters())
    print(f"\n解码器参数量: {total_params:,}")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
    print("=" * 60)
