"""
从I2L-MeshNet提取特征用于行为识别
使用训练好的checkpoint提取关节和网格特征
"""

import sys
import os
import argparse
from tqdm import tqdm
import numpy as np
import h5py

# 添加I2L-MeshNet路径（项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'main'))
sys.path.insert(0, os.path.join(project_root, 'common'))
print(f"项目根目录: {project_root}")

import torch
import torch.backends.cudnn as cudnn

from main.config import cfg as i2l_cfg
from main.model import get_model
from data.Human36M.Human36M import Human36M


def load_model(checkpoint_path, device):
    """加载I2L-MeshNet模型"""
    print(f"加载模型: {checkpoint_path}")
    
    # 设置配置（Human36M使用SMPL，有6890个顶点，24个关节）
    vertex_num = 6890
    joint_num = 24
    
    # 使用 get_model 函数创建模型
    model = get_model(vertex_num, joint_num, mode='test')
    model = model.to(device)
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['network'], strict=False)
    model.eval()
    
    print("✓ 模型加载成功")
    return model


def extract_features_for_subject(model, subject, output_dir, device):
    """为一个subject提取特征"""
    print(f"\n处理 Subject: {subject}")
    
    # 创建Human36M数据集
    # Human36M需要两个参数: transform 和 data_split
    import torchvision.transforms as transforms
    transform = transforms.ToTensor()
    data_split = 'test' if subject in ['S9', 'S11'] else 'train'
    dataset = Human36M(transform, data_split)
    
    # 过滤当前subject的数据（同时保存原始索引）
    subject_data = [(i, d) for i, d in enumerate(dataset.datalist) if str(d.get('subject', '')) == subject]
    
    if len(subject_data) == 0:
        # 尝试数字匹配
        subject_num = int(subject[1:]) if subject.startswith('S') else subject
        subject_data = [(i, d) for i, d in enumerate(dataset.datalist) if d.get('subject') == subject_num]
    
    if len(subject_data) == 0:
        print(f"警告: 没有找到 {subject} 的数据")
        print(f"数据集中的subjects: {set(d.get('subject') for d in dataset.datalist[:10])}")
        return
    
    print(f"找到 {len(subject_data)} 个样本")
    
    # 创建HDF5文件
    output_file = os.path.join(output_dir, f'features_{subject}.h5')
    h5f = h5py.File(output_file, 'w')
    
    # 按视频组织数据
    video_features = {}  # {video_id: {'joints': [], 'mesh': [], 'label': int}}
    
    with torch.no_grad():
        for orig_idx, data_item in tqdm(subject_data, desc=f'{subject}'):
            try:
                # 获取数据（使用原始索引）
                data = dataset.__getitem__(orig_idx)
                
                # 准备输入
                img = data['img'].unsqueeze(0).to(device)  # (1, 3, 256, 256)
                
                # I2L-MeshNet前向传播
                output = model(img)
                
                # 提取特征
                # 注意：根据I2L-MeshNet的实际输出调整
                joint_coord = output['joint_coord'][0].cpu().numpy()  # (24, 3)
                mesh_coord = output['mesh_coord'][0].cpu().numpy()    # (6890, 3)
                
                # 获取视频ID和动作标签
                video_id = data_item.get('video_id', f'video_{idx:03d}')
                action = data_item.get('action', 'Unknown')
                
                # 动作标签映射（Human3.6M的15个动作）
                action_map = {
                    'Directions': 0, 'Discussion': 1, 'Eating': 2,
                    'Greeting': 3, 'Phoning': 4, 'Photo': 5,
                    'Posing': 6, 'Purchases': 7, 'Sitting': 8,
                    'SittingDown': 9, 'Smoking': 10, 'Waiting': 11,
                    'WalkDog': 12, 'Walking': 13, 'WalkTogether': 14
                }
                action_label = action_map.get(action, 0)
                
                # 累积同一视频的帧
                if video_id not in video_features:
                    video_features[video_id] = {
                        'joints': [],
                        'mesh': [],
                        'label': action_label
                    }
                
                video_features[video_id]['joints'].append(joint_coord)
                video_features[video_id]['mesh'].append(mesh_coord)
                
            except Exception as e:
                import traceback
                print(f"处理样本 {orig_idx} 时出错: {e}")
                traceback.print_exc()
                break  # 第一个错误时停止，方便调试
                continue
    
    # 保存到HDF5
    print(f"保存到 {output_file}...")
    for video_id, features in video_features.items():
        grp = h5f.create_group(video_id)
        
        # 转换为numpy数组
        joints_array = np.stack(features['joints'], axis=0)  # (T, 24, 3)
        mesh_array = np.stack(features['mesh'], axis=0)      # (T, 6890, 3)
        
        grp.create_dataset('joints', data=joints_array, compression='gzip')
        grp.create_dataset('mesh', data=mesh_array, compression='gzip')
        grp.create_dataset('action_label', data=features['label'])
    
    h5f.close()
    print(f"✓ {subject} 完成，保存了 {len(video_features)} 个视频")


def main():
    parser = argparse.ArgumentParser(description='从I2L-MeshNet提取特征')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='I2L-MeshNet checkpoint路径（.pth.tar文件）')
    parser.add_argument('--output_dir', type=str, 
                       default='../features',
                       help='特征保存目录')
    parser.add_argument('--subjects', type=str, nargs='+',
                       default=['S1', 'S5', 'S6', 'S7', 'S8', 'S9', 'S11'],
                       help='要处理的subjects')
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU ID')
    
    args = parser.parse_args()
    
    # 设置GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载模型
    model = load_model(args.checkpoint, device)
    
    # 对每个subject提取特征
    for subject in args.subjects:
        try:
            extract_features_for_subject(model, subject, args.output_dir, device)
        except Exception as e:
            print(f"处理 {subject} 时出错: {e}")
            continue
    
    print("\n" + "="*60)
    print("特征提取完成！")
    print("="*60)
    print(f"特征文件保存在: {args.output_dir}")
    print("\n下一步:")
    print("  cd action_recognition")
    print("  python scripts/train.py")


if __name__ == '__main__':
    main()
