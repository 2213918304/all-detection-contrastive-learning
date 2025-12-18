"""
完整的编码器-解码器模型（摔倒检测专用）
架构：编码器 → 隐空间 → 解码器 + 分类器
"""

import torch
import torch.nn as nn

from .fusion_module import MultiModalFusion
from .temporal_module import TemporalLSTM, TemporalTransformer
from .latent_mapper import LatentSpaceMapper
from .classifier import ActionClassifier
from .decoder import PoseDecoder


class FallDetectionModel(nn.Module):
    """
    摔倒检测模型（编码器-解码器架构）
    
    流程：
    1. 多模态融合（关节+网格）
    2. 时序编码（LSTM/Transformer）
    3. 隐空间映射
    4. 解码器分支：重建姿态
    5. 分类器分支：摔倒检测
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # 1. 多模态融合
        self.fusion = MultiModalFusion(
            joint_dim=config.ENCODER.JOINT_DIM,
            mesh_dim=config.ENCODER.MESH_DIM,
            output_dim=config.ENCODER.FUSION_DIM
        )
        
        # 2. 时序编码器
        if config.ENCODER.TEMPORAL_TYPE == 'lstm':
            self.temporal = TemporalLSTM(
                input_dim=config.ENCODER.FUSION_DIM,
                hidden_dim=config.ENCODER.HIDDEN_DIM,
                num_layers=config.ENCODER.NUM_LAYERS,
                dropout=config.ENCODER.DROPOUT
            )
        else:
            self.temporal = TemporalTransformer(
                d_model=config.ENCODER.FUSION_DIM,
                nhead=8,
                num_layers=config.ENCODER.NUM_LAYERS,
                dropout=config.ENCODER.DROPOUT
            )
        
        # 3. 隐空间映射（可选，用于对比学习）
        self.use_latent_mapper = hasattr(config, 'LOSS') and config.LOSS.CONTRASTIVE_WEIGHT > 0
        if self.use_latent_mapper:
            self.latent_mapper = LatentSpaceMapper(
                input_dim=config.ENCODER.HIDDEN_DIM,
                latent_dim=config.DECODER.LATENT_DIM,
                dropout=config.ENCODER.DROPOUT
            )
            classifier_input_dim = config.DECODER.LATENT_DIM
        else:
            classifier_input_dim = config.ENCODER.HIDDEN_DIM
        
        # 4. 解码器（重建姿态）
        self.decoder = PoseDecoder(
            latent_dim=config.DECODER.LATENT_DIM,
            seq_length=config.DATASET.SEQ_LENGTH,
            reconstruct_joints=config.DECODER.RECONSTRUCT_JOINTS,
            reconstruct_mesh=config.DECODER.RECONSTRUCT_MESH
        )
        
        # 5. 分类器（摔倒检测）
        self.classifier = ActionClassifier(
            latent_dim=classifier_input_dim,
            num_classes=config.DATASET.NUM_CLASSES,
            dropout=config.CLASSIFIER.DROPOUT
        )
    
    def forward(self, joints, mesh, mask=None, return_all=False):
        """
        Args:
            joints: (B, T, 24, 3)
            mesh: (B, T, 6890, 3)
            mask: (B, T) padding mask
            return_all: 是否返回所有中间结果
        Returns:
            outputs: dict
                'logits': (B, num_classes) 分类logits
                'reconstructed': dict  重建的姿态
                    'joints': (B, T, 24, 3)
                    'mesh': (B, T, 6890, 3)
                'latent': (B, latent_dim) if return_all
                'fusion_features': (B, T, fusion_dim) if return_all
        """
        # 1. 多模态融合
        fused, att_weights = self.fusion(joints, mesh)  # (B, T, 512)
        
        # 2. 时序编码
        temporal_features, _ = self.temporal(fused, mask)  # (B, 256)
        
        # 3. 隐空间映射
        if self.use_latent_mapper:
            latent = self.latent_mapper(temporal_features)  # (B, 128)
        else:
            latent = temporal_features
        
        # 4. 解码器：重建姿态
        reconstructed = self.decoder(latent)
        
        # 5. 分类器：摔倒检测
        logits, _ = self.classifier(latent if self.use_latent_mapper else temporal_features)
        
        # 输出
        outputs = {
            'logits': logits,
            'reconstructed': reconstructed
        }
        
        if return_all:
            outputs['latent'] = latent
            outputs['fusion_features'] = fused
            outputs['attention_weights'] = att_weights
            outputs['temporal_features'] = temporal_features
        
        return outputs
    
    def extract_features(self, joints, mesh, mask=None):
        """提取隐空间特征（用于可视化、检索等）"""
        fused, _ = self.fusion(joints, mesh)
        temporal_features, _ = self.temporal(fused, mask)
        
        if self.use_latent_mapper:
            latent = self.latent_mapper(temporal_features)
            return latent
        else:
            return temporal_features
    
    def predict(self, joints, mesh, mask=None):
        """预测（返回类别和概率）"""
        outputs = self.forward(joints, mesh, mask)
        logits = outputs['logits']
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)
        
        return {
            'predictions': preds,
            'probabilities': probs,
            'reconstructed': outputs['reconstructed']
        }


def build_fall_detection_model(config):
    """构建摔倒检测模型"""
    model = FallDetectionModel(config)
    return model


def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable
    }


if __name__ == "__main__":
    print("=" * 60)
    print("测试摔倒检测模型（编码器-解码器）")
    print("=" * 60)
    
    # 创建配置
    from easydict import EasyDict as edict
    
    config = edict()
    config.DATASET = edict()
    config.DATASET.NUM_CLASSES = 2
    config.DATASET.SEQ_LENGTH = 16
    
    config.ENCODER = edict()
    config.ENCODER.JOINT_DIM = 256
    config.ENCODER.MESH_DIM = 256
    config.ENCODER.FUSION_DIM = 512
    config.ENCODER.TEMPORAL_TYPE = 'lstm'
    config.ENCODER.HIDDEN_DIM = 256
    config.ENCODER.NUM_LAYERS = 2
    config.ENCODER.DROPOUT = 0.3
    
    config.DECODER = edict()
    config.DECODER.LATENT_DIM = 256
    config.DECODER.RECONSTRUCT_JOINTS = True
    config.DECODER.RECONSTRUCT_MESH = True
    
    config.CLASSIFIER = edict()
    config.CLASSIFIER.HIDDEN_DIM = 128
    config.CLASSIFIER.DROPOUT = 0.5
    
    config.LOSS = edict()
    config.LOSS.CONTRASTIVE_WEIGHT = 0.3
    
    # 创建模型
    model = build_fall_detection_model(config)
    print("\n模型创建成功!")
    
    # 测试前向传播
    print("\n测试前向传播...")
    joints = torch.randn(4, 16, 24, 3)
    mesh = torch.randn(4, 16, 6890, 3)
    mask = torch.ones(4, 16, dtype=torch.bool)
    
    outputs = model(joints, mesh, mask, return_all=True)
    
    print(f"\n输入:")
    print(f"  joints: {joints.shape}")
    print(f"  mesh: {mesh.shape}")
    print(f"\n输出:")
    print(f"  logits: {outputs['logits'].shape}")
    print(f"  重建关节: {outputs['reconstructed']['joints'].shape}")
    print(f"  重建网格: {outputs['reconstructed']['mesh'].shape}")
    print(f"  隐空间: {outputs['latent'].shape}")
    
    # 测试预测
    print("\n测试预测...")
    pred_outputs = model.predict(joints, mesh, mask)
    print(f"  predictions: {pred_outputs['predictions'].shape}")
    print(f"  probabilities: {pred_outputs['probabilities'].shape}")
    print(f"  示例预测: {pred_outputs['predictions'][:4]}")
    print(f"  示例概率: {pred_outputs['probabilities'][0]}")
    
    # 参数量
    params = count_parameters(model)
    print(f"\n模型参数:")
    print(f"  总参数: {params['total']:,}")
    print(f"  可训练: {params['trainable']:,}")
    print(f"  不可训练: {params['non_trainable']:,}")
    
    # 测试梯度
    print("\n测试梯度...")
    loss = outputs['logits'].sum() + outputs['reconstructed']['joints'].sum()
    loss.backward()
    print("  ✓ 梯度计算正常")
    
    print("\n" + "=" * 60)
    print("测试完成! ✓")
    print("=" * 60)
