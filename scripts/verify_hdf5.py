"""
验证HDF5特征文件
检查数据格式、维度、内容是否正确
"""

import h5py
import numpy as np
import os
import sys

# 动作标签映射
ACTION_NAMES = [
    'Directions', 'Discussion', 'Eating', 'Greeting',
    'Phoning', 'Photo', 'Posing', 'Purchases',
    'Sitting', 'SittingDown', 'Smoking', 'Waiting',
    'WalkDog', 'Walking', 'WalkTogether'
]


def verify_hdf5_file(file_path):
    """验证单个HDF5文件"""
    print(f"\n{'='*60}")
    print(f"验证文件: {os.path.basename(file_path)}")
    print(f"{'='*60}\n")
    
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return False
    
    # 文件大小
    size_mb = os.path.getsize(file_path) / (1024*1024)
    print(f"文件大小: {size_mb:.2f} MB")
    
    try:
        with h5py.File(file_path, 'r') as f:
            # 获取所有视频ID
            video_ids = list(f.keys())
            print(f"视频数量: {len(video_ids)}")
            
            if len(video_ids) == 0:
                print("❌ 文件为空，没有视频数据")
                return False
            
            # 统计信息
            total_frames = 0
            action_counts = {i: 0 for i in range(15)}
            
            # 检查前3个视频的详细信息
            print(f"\n检查前3个视频:")
            for i, video_id in enumerate(video_ids[:3]):
                print(f"\n视频 {i+1}: {video_id}")
                grp = f[video_id]
                
                # 检查必需的数据集
                required_keys = ['joints', 'mesh', 'action_label']
                for key in required_keys:
                    if key not in grp:
                        print(f"  ❌ 缺少 '{key}' 数据集")
                        return False
                
                # 检查joints
                joints = grp['joints']
                print(f"  joints 形状: {joints.shape}")
                if len(joints.shape) != 3 or joints.shape[1] != 24 or joints.shape[2] != 3:
                    print(f"  ❌ joints形状错误! 应该是 (T, 24, 3)")
                    return False
                
                # 检查mesh
                mesh = grp['mesh']
                print(f"  mesh 形状: {mesh.shape}")
                if len(mesh.shape) != 3 or mesh.shape[1] != 6890 or mesh.shape[2] != 3:
                    print(f"  ❌ mesh形状错误! 应该是 (T, 6890, 3)")
                    return False
                
                # 检查action_label
                action_label = grp['action_label'][()]
                print(f"  动作标签: {action_label} ({ACTION_NAMES[action_label]})")
                if not (0 <= action_label < 15):
                    print(f"  ❌ 动作标签超出范围! 应该在 0-14 之间")
                    return False
                
                # 检查数据范围
                joints_data = joints[:]
                mesh_data = mesh[:]
                
                print(f"  joints 数值范围: [{joints_data.min():.2f}, {joints_data.max():.2f}]")
                print(f"  mesh 数值范围: [{mesh_data.min():.2f}, {mesh_data.max():.2f}]")
                
                # 检查是否有NaN或Inf
                if np.isnan(joints_data).any() or np.isinf(joints_data).any():
                    print(f"  ❌ joints包含NaN或Inf!")
                    return False
                if np.isnan(mesh_data).any() or np.isinf(mesh_data).any():
                    print(f"  ❌ mesh包含NaN或Inf!")
                    return False
                
                total_frames += joints.shape[0]
                action_counts[action_label] += 1
            
            # 统计所有视频
            print(f"\n统计所有视频:")
            for video_id in video_ids:
                grp = f[video_id]
                total_frames += grp['joints'].shape[0]
                action_label = grp['action_label'][()]
                action_counts[action_label] += 1
            
            print(f"  总帧数: {total_frames}")
            print(f"  平均每视频: {total_frames/len(video_ids):.1f} 帧")
            
            # 动作分布
            print(f"\n动作分布:")
            for action_idx, count in action_counts.items():
                if count > 0:
                    print(f"  {action_idx:2d}. {ACTION_NAMES[action_idx]:15s}: {count:3d} 个视频")
            
            print(f"\n✅ 文件验证通过!")
            return True
            
    except Exception as e:
        print(f"❌ 验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='验证HDF5特征文件')
    parser.add_argument('--file', type=str, help='单个HDF5文件路径')
    parser.add_argument('--dir', type=str, default='../features',
                       help='HDF5文件目录（验证所有文件）')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("HDF5特征文件验证工具")
    print("="*60)
    
    if args.file:
        # 验证单个文件
        verify_hdf5_file(args.file)
    else:
        # 验证目录中的所有文件
        if not os.path.exists(args.dir):
            print(f"❌ 目录不存在: {args.dir}")
            return
        
        h5_files = [f for f in os.listdir(args.dir) if f.endswith('.h5')]
        
        if len(h5_files) == 0:
            print(f"❌ 目录中没有找到.h5文件: {args.dir}")
            return
        
        print(f"找到 {len(h5_files)} 个HDF5文件\n")
        
        success_count = 0
        for h5_file in h5_files:
            file_path = os.path.join(args.dir, h5_file)
            if verify_hdf5_file(file_path):
                success_count += 1
        
        print("\n" + "="*60)
        print(f"验证完成: {success_count}/{len(h5_files)} 个文件通过")
        print("="*60 + "\n")


if __name__ == '__main__':
    main()
