"""
多模态特征融合模块
关节编码器 + 网格编码器 + 注意力融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class JointEncoder(nn.Module):
    """关节编码器: (B, T, 24, 3) -> (B, T, 256)"""

    def __init__(self, num_joints=24, joint_dim=3, output_dim=256):
        super().__init__()
        input_dim = num_joints * joint_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        B, T, _, _ = x.shape
        x = x.reshape(B, T, -1)
        return self.mlp(x)


class MeshEncoder(nn.Module):
    """网格编码器 (PointNet风格): (B, T, 6890, 3) -> (B, T, 256)"""

    def __init__(self, vertex_dim=3, output_dim=256):
        super().__init__()
        self.conv1 = nn.Conv1d(vertex_dim, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.fc = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        B, T, V, D = x.shape
        x = x.reshape(B * T, V, D).permute(0, 2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, dim=2)[0]
        x = self.fc(x)
        return x.reshape(B, T, -1)


class MultiModalFusion(nn.Module):
    """注意力融合关节与网格特征"""

    def __init__(self, joint_dim=256, mesh_dim=256, output_dim=512):
        super().__init__()
        self.joint_encoder = JointEncoder(output_dim=joint_dim)
        self.mesh_encoder = MeshEncoder(output_dim=mesh_dim)
        self.attention = nn.Sequential(
            nn.Linear(joint_dim + mesh_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 2),
            nn.Softmax(dim=-1)
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(joint_dim + mesh_dim, output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

    def forward(self, joints, mesh):
        joint_feat = self.joint_encoder(joints)
        mesh_feat = self.mesh_encoder(mesh)
        concat = torch.cat([joint_feat, mesh_feat], dim=-1)
        att = self.attention(concat)
        fused = torch.cat([
            joint_feat * att[:, :, 0:1],
            mesh_feat * att[:, :, 1:2]
        ], dim=-1)
        return self.fusion_proj(fused), att


if __name__ == "__main__":
    fusion = MultiModalFusion()
    joints = torch.randn(2, 16, 24, 3)
    mesh = torch.randn(2, 16, 6890, 3)
    fused, att = fusion(joints, mesh)
    print("fused:", fused.shape)
    print("attention:", att.shape)
