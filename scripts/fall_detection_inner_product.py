"""
摔倒检测 - 滑动窗口内积方法
老师说的最终目标：用训练好的模型提取隐特征，用内积做二分类

流程：
1. 加载训练好的四分支对比学习模型
2. 滑动窗口提取序列特征
3. 相邻窗口做内积，检测突变
4. 突变 = 摔倒

老师原话：
- "跌倒之前和跌倒之后会发生剧烈的变化"
- "相似的姿态就拉近了，不同姿态就拉远了，这样空间像是连续空间了"
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

from config_fall_detection import cfg
from models.full_model_with_decoder import FallDetectionModel


def parse_args():
    parser = argparse.ArgumentParser(description='摔倒检测 - 滑动窗口内积方法')
    parser.add_argument('--checkpoint', type=str, required=True, help='训练好的模型路径')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--window_size', type=int, default=16, help='滑动窗口大小（帧数）')
    parser.add_argument('--stride', type=int, default=8, help='滑动步长')
    parser.add_argument('--threshold', type=float, default=0.7, help='内积阈值，低于此值判断为摔倒')
    return parser.parse_args()


class SlidingWindowFallDetector:
    """
    滑动窗口摔倒检测器
    
    原理：
    1. 用滑动窗口切分视频序列
    2. 每个窗口提取一个特征向量
    3. 相邻窗口做内积
    4. 内积突然下降 = 姿态突变 = 摔倒
    """
    
    def __init__(self, checkpoint_path, device='cuda', window_size=16, stride=8):
        self.device = device
        self.window_size = window_size
        self.stride = stride
        
        # 加载模型
        print(f"加载模型: {checkpoint_path}")
        self.model = FallDetectionModel(cfg)
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(device)
        self.model.eval()
        
        print(f"模型加载完成，epoch: {checkpoint['epoch']}")
        print(f"窗口大小: {window_size}, 步长: {stride}")
    
    def extract_window_feature(self, joints_window, mesh_window):
        """
        提取单个窗口的特征
        
        Args:
            joints_window: (T, 24, 3) 关节序列
            mesh_window: (T, 6890, 3) 网格序列
        
        Returns:
            feature: (256,) 归一化特征向量
        """
        with torch.no_grad():
            # 添加batch维度
            joints = joints_window.unsqueeze(0).to(self.device)
            mesh = mesh_window.unsqueeze(0).to(self.device)
            
            outputs = self.model(joints, mesh, return_all=True)
            feature = outputs['latent'].squeeze(0)
            
            # L2归一化
            feature = F.normalize(feature, p=2, dim=-1)
        
        return feature
    
    def extract_all_features(self, joints_seq, mesh_seq):
        """
        滑动窗口提取所有特征
        
        Args:
            joints_seq: (N, 24, 3) 完整关节序列
            mesh_seq: (N, 6890, 3) 完整网格序列
        
        Returns:
            features: list of (256,) 特征向量
            timestamps: list of 窗口中心时间点
        """
        N = joints_seq.shape[0]
        features = []
        timestamps = []
        
        # 滑动窗口
        for start in range(0, N - self.window_size + 1, self.stride):
            end = start + self.window_size
            
            joints_window = joints_seq[start:end]
            mesh_window = mesh_seq[start:end]
            
            feature = self.extract_window_feature(joints_window, mesh_window)
            features.append(feature)
            timestamps.append((start + end) // 2)  # 窗口中心
        
        return features, timestamps
    
    def compute_similarity_curve(self, features):
        """
        计算相邻窗口的相似度曲线
        
        Args:
            features: list of 特征向量
        
        Returns:
            similarities: 相邻窗口内积值
        """
        similarities = []
        
        for i in range(1, len(features)):
            sim = torch.dot(features[i-1], features[i]).item()
            similarities.append(sim)
        
        return similarities
    
    def detect_falls(self, similarities, timestamps, threshold=0.7):
        """
        检测摔倒时刻
        
        Args:
            similarities: 相似度曲线
            timestamps: 时间戳
            threshold: 阈值
        
        Returns:
            fall_times: 检测到的摔倒时刻
        """
        fall_times = []
        
        for i, sim in enumerate(similarities):
            if sim < threshold:
                # 相似度低于阈值，可能是摔倒
                fall_times.append({
                    'time': timestamps[i+1],  # 后一个窗口的时间
                    'similarity': sim,
                    'drop': similarities[i-1] - sim if i > 0 else 0
                })
        
        return fall_times
    
    def detect_video(self, joints_seq, mesh_seq, threshold=0.7):
        """
        检测整个视频序列
        
        Args:
            joints_seq: (N, 24, 3) 关节序列
            mesh_seq: (N, 6890, 3) 网格序列
            threshold: 内积阈值
        
        Returns:
            result: 检测结果
        """
        # 转tensor
        if isinstance(joints_seq, np.ndarray):
            joints_seq = torch.from_numpy(joints_seq).float()
            mesh_seq = torch.from_numpy(mesh_seq).float()
        
        # 提取特征
        print("提取滑动窗口特征...")
        features, timestamps = self.extract_all_features(joints_seq, mesh_seq)
        print(f"  共 {len(features)} 个窗口")
        
        # 计算相似度曲线
        similarities = self.compute_similarity_curve(features)
        
        # 检测摔倒
        fall_times = self.detect_falls(similarities, timestamps, threshold)
        
        return {
            'features': features,
            'timestamps': timestamps,
            'similarities': similarities,
            'fall_times': fall_times,
            'has_fall': len(fall_times) > 0
        }
    
    def visualize(self, result, save_path=None):
        """
        可视化相似度曲线
        """
        timestamps = result['timestamps'][1:]  # 相似度比时间戳少1
        similarities = result['similarities']
        fall_times = result['fall_times']
        
        plt.figure(figsize=(12, 4))
        plt.plot(timestamps, similarities, 'b-', linewidth=2, label='相似度')
        plt.axhline(y=0.7, color='r', linestyle='--', label='阈值')
        
        # 标记摔倒点
        for fall in fall_times:
            plt.axvline(x=fall['time'], color='r', alpha=0.5)
            plt.scatter([fall['time']], [fall['similarity']], 
                       color='r', s=100, zorder=5, label='摔倒')
        
        plt.xlabel('帧')
        plt.ylabel('内积相似度')
        plt.title('滑动窗口内积检测')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.1)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"图片保存到: {save_path}")
        
        plt.show()


def demo():
    """演示用法"""
    args = parse_args()
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建检测器
    detector = SlidingWindowFallDetector(
        args.checkpoint, 
        device,
        window_size=args.window_size,
        stride=args.stride
    )
    
    print("\n" + "="*60)
    print("滑动窗口摔倒检测器已准备就绪")
    print("="*60)
    
    print("\n使用方法:")
    print("```python")
    print("# 1. 加载视频的关节和网格序列")
    print("joints_seq = ...  # (N, 24, 3)")
    print("mesh_seq = ...    # (N, 6890, 3)")
    print("")
    print("# 2. 检测")
    print("result = detector.detect_video(joints_seq, mesh_seq, threshold=0.7)")
    print("")
    print("# 3. 查看结果")
    print("if result['has_fall']:")
    print("    print('检测到摔倒！')")
    print("    for fall in result['fall_times']:")
    print("        print(f'  时刻: {fall[\"time\"]}, 相似度: {fall[\"similarity\"]:.3f}')")
    print("")
    print("# 4. 可视化")
    print("detector.visualize(result, 'fall_detection.png')")
    print("```")
    
    # 模拟数据测试
    print("\n" + "="*60)
    print("模拟数据测试")
    print("="*60)
    
    # 生成模拟数据：正常 -> 摔倒 -> 躺着
    N = 200  # 200帧
    joints_seq = torch.randn(N, 24, 3)
    mesh_seq = torch.randn(N, 6890, 3)
    
    # 模拟摔倒：在第100帧附近加入突变
    joints_seq[100:] += 2.0  # 姿态突变
    mesh_seq[100:] += 2.0
    
    result = detector.detect_video(joints_seq, mesh_seq, threshold=args.threshold)
    
    print(f"\n检测结果:")
    print(f"  窗口数: {len(result['features'])}")
    print(f"  是否摔倒: {result['has_fall']}")
    if result['fall_times']:
        print(f"  摔倒时刻:")
        for fall in result['fall_times']:
            print(f"    帧 {fall['time']}, 相似度 {fall['similarity']:.3f}")


if __name__ == '__main__':
    demo()
