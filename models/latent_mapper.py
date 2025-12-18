"""
隐空间映射模块
将时序特征映射到归一化的隐空间，用于对比学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentSpaceMapper(nn.Module):
    """
    隐空间映射器
    输入: (B, 256) -> 输出: (B, 128) [L2归一化]
    
    作用:
    1. 将特征映射到低维隐空间
    2. L2归一化到单位超球面
    3. 确保相似动作在隐空间中接近（对比学习）
    """
    
    def __init__(self, input_dim=256, latent_dim=128, dropout=0.5):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(256, latent_dim)
        )
        
        self.latent_dim = latent_dim
    
    def forward(self, x, normalize=False):
        """
        Args:
            x: (B, input_dim) 时序特征
            normalize: 是否进行L2归一化（默认False，让loss函数控制）
        Returns:
            latent: (B, latent_dim) 隐空间表示
        """
        # 映射到隐空间
        latent = self.encoder(x)  # (B, latent_dim)
        
        # L2归一化（归一化到单位超球面）
        # 注意：默认不归一化，让loss函数决定是否归一化
        # 这样可以保留原始距离信息
        if normalize:
            latent = F.normalize(latent, p=2, dim=-1)
        
        return latent
    
    def compute_similarity(self, latent1, latent2):
        """
        计算两个隐空间表示的余弦相似度
        
        Args:
            latent1: (B1, latent_dim)
            latent2: (B2, latent_dim)
        Returns:
            similarity: (B1, B2) 相似度矩阵
        """
        # 已经归一化的情况下，余弦相似度 = 点积
        similarity = torch.mm(latent1, latent2.T)  # (B1, B2)
        return similarity


class LatentSpaceMapperWithProjection(nn.Module):
    """
    带投影头的隐空间映射器（用于对比学习）
    使用MoCo v2风格的projection head
    """
    
    def __init__(self, input_dim=256, latent_dim=128, projection_dim=128, dropout=0.5):
        super().__init__()
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, latent_dim)
        )
        
        # 投影头（用于对比学习）
        self.projection_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, projection_dim)
        )
        
        self.latent_dim = latent_dim
        self.projection_dim = projection_dim
    
    def forward(self, x, return_projection=False):
        """
        Args:
            x: (B, input_dim)
            return_projection: 是否返回投影特征
        Returns:
            latent: (B, latent_dim) 归一化的隐空间表示
            projection: (B, projection_dim) 投影特征（可选）
        """
        # 编码
        latent = self.encoder(x)  # (B, latent_dim)
        latent = F.normalize(latent, p=2, dim=-1)
        
        if return_projection:
            # 投影（用于对比学习损失）
            projection = self.projection_head(latent)  # (B, projection_dim)
            projection = F.normalize(projection, p=2, dim=-1)
            return latent, projection
        
        return latent


if __name__ == "__main__":
    print("测试隐空间映射模块...")
    print("=" * 60)
    
    # 测试基础版本
    print("1. 测试 LatentSpaceMapper...")
    mapper = LatentSpaceMapper(input_dim=256, latent_dim=128)
    
    x = torch.randn(4, 256)  # (B, 256)
    latent = mapper(x)
    
    print(f"输入 shape: {x.shape}")
    print(f"输出 shape: {latent.shape}")
    print(f"输出范数: {torch.norm(latent, p=2, dim=-1)}")  # 应该都接近1.0
    print(f"输出范围: [{latent.min():.3f}, {latent.max():.3f}]")
    
    # 测试相似度计算
    print("\n2. 测试相似度计算...")
    x1 = torch.randn(2, 256)
    x2 = torch.randn(3, 256)
    
    latent1 = mapper(x1)  # (2, 128)
    latent2 = mapper(x2)  # (3, 128)
    
    similarity = mapper.compute_similarity(latent1, latent2)  # (2, 3)
    print(f"相似度矩阵 shape: {similarity.shape}")
    print(f"相似度范围: [{similarity.min():.3f}, {similarity.max():.3f}]")
    print("相似度矩阵:")
    print(similarity)
    
    # 测试带投影头的版本
    print("\n3. 测试 LatentSpaceMapperWithProjection...")
    mapper_proj = LatentSpaceMapperWithProjection(
        input_dim=256, 
        latent_dim=128, 
        projection_dim=128
    )
    
    x = torch.randn(4, 256)
    latent, projection = mapper_proj(x, return_projection=True)
    
    print(f"输入 shape: {x.shape}")
    print(f"隐空间表示 shape: {latent.shape}")
    print(f"投影特征 shape: {projection.shape}")
    print(f"隐空间表示范数: {torch.norm(latent, p=2, dim=-1)}")
    print(f"投影特征范数: {torch.norm(projection, p=2, dim=-1)}")
    
    # 测试批量推理
    print("\n4. 测试批量推理性能...")
    import time
    
    mapper.eval()
    large_batch = torch.randn(128, 256)
    
    with torch.no_grad():
        start = time.time()
        for _ in range(100):
            _ = mapper(large_batch)
        end = time.time()
    
    print(f"100次推理耗时: {(end-start)*1000:.2f}ms")
    print(f"平均每次: {(end-start)*10:.2f}ms")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
