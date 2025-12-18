"""
推理脚本
输入关节/网格数据，输出动作类别和特征
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import numpy as np
import h5py
from tqdm import tqdm

from config_fall_detection import cfg
from models.full_model_with_decoder import FallDetectionModel


# 动作类别名称
ACTION_NAMES = [
    'Directions', 'Discussion', 'Eating', 'Greeting', 'Phoning',
    'Posing', 'Purchases', 'Sitting', 'SittingDown', 'Smoking',
    'Photo', 'Waiting', 'Walking', 'WalkDog', 'WalkTogether'
]


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    model = FallDetectionModel(cfg).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


def predict_single(model, joints, mesh, device):
    """
    单个样本预测
    
    Args:
        joints: (T, 24, 3) 或 (B, T, 24, 3)
        mesh: (T, 6890, 3) 或 (B, T, 6890, 3)
    
    Returns:
        action_id: 预测的动作ID
        action_name: 动作名称
        confidence: 置信度
        latent: 隐空间特征 (128,)
    """
    model.eval()
    
    # 确保是batch形式
    if joints.dim() == 3:
        joints = joints.unsqueeze(0)
        mesh = mesh.unsqueeze(0)
    
    joints = joints.to(device)
    mesh = mesh.to(device)
    
    with torch.no_grad():
        outputs = model(joints, mesh, return_all=True)
        
        logits = outputs['logits']  # (B, 15)
        latent = outputs['latent']  # (B, 128)
        
        probs = torch.softmax(logits, dim=-1)
        confidence, action_id = probs.max(dim=-1)
    
    action_id = action_id.item()
    confidence = confidence.item()
    action_name = ACTION_NAMES[action_id]
    latent = latent.squeeze().cpu().numpy()
    
    return action_id, action_name, confidence, latent


def predict_batch(model, dataloader, device):
    """批量预测"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_latents = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='推理'):
            joints = batch['joints'].to(device)
            mesh = batch['mesh'].to(device)
            labels = batch['label'].squeeze()
            
            outputs = model(joints, mesh, return_all=True)
            
            probs = torch.softmax(outputs['logits'], dim=-1)
            _, preds = probs.max(dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_latents.append(outputs['latent'].cpu().numpy())
    
    all_latents = np.vstack(all_latents)
    
    return np.array(all_preds), np.array(all_labels), all_latents


def compute_similarity(latent1, latent2, method='cosine'):
    """计算两个特征的相似度"""
    if method == 'cosine':
        latent1 = latent1 / np.linalg.norm(latent1)
        latent2 = latent2 / np.linalg.norm(latent2)
        return np.dot(latent1, latent2)
    elif method == 'euclidean':
        return -np.linalg.norm(latent1 - latent2)
    else:
        raise ValueError(f"Unknown method: {method}")


def demo_from_hdf5(checkpoint_path, hdf5_path, device):
    """从HDF5文件演示推理"""
    print(f"\n加载模型: {checkpoint_path}")
    model = load_model(checkpoint_path, device)
    
    print(f"读取数据: {hdf5_path}")
    
    with h5py.File(hdf5_path, 'r') as f:
        video_ids = list(f.keys())[:5]  # 取前5个视频
        
        print(f"\n{'='*60}")
        print("推理结果")
        print(f"{'='*60}")
        
        latents = []
        
        for video_id in video_ids:
            group = f[video_id]
            joints = torch.FloatTensor(group['joints'][:16])  # 取前16帧
            mesh = torch.FloatTensor(group['mesh'][:16])
            true_label = group.attrs.get('action_label', -1)
            action_name_gt = group.attrs.get('action_name', 'Unknown')
            
            action_id, action_name, confidence, latent = predict_single(
                model, joints, mesh, device
            )
            
            latents.append(latent)
            
            status = "✓" if action_id == true_label else "✗"
            print(f"\n{video_id}:")
            print(f"  真实: {action_name_gt} (label={true_label})")
            print(f"  预测: {action_name} (label={action_id}) {status}")
            print(f"  置信度: {confidence:.4f}")
        
        # 计算特征相似度
        print(f"\n{'='*60}")
        print("特征相似度矩阵 (余弦相似度)")
        print(f"{'='*60}")
        
        n = len(latents)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                sim_matrix[i, j] = compute_similarity(latents[i], latents[j])
        
        # 打印相似度矩阵
        print("\n     " + "  ".join([f"V{i}" for i in range(n)]))
        for i in range(n):
            row = "  ".join([f"{sim_matrix[i,j]:.2f}" for j in range(n)])
            print(f"V{i}   {row}")


def main():
    parser = argparse.ArgumentParser(description='动作识别推理')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型路径')
    parser.add_argument('--input', type=str, required=True, help='输入HDF5文件')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    demo_from_hdf5(args.checkpoint, args.input, device)


if __name__ == '__main__':
    main()
