"""
直接从JSON注释文件提取特征（不需要图像）
提取 joints 和 mesh 坐标，保存为 HDF5
"""

import sys
import os
import json
import argparse
import numpy as np
import h5py
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'main'))
sys.path.insert(0, os.path.join(project_root, 'common'))

print(f"项目根目录: {project_root}")

import torch
from main.config import cfg


def load_smpl_layer():
    """加载SMPL层用于生成mesh"""
    try:
        from utils.smpl import SMPL
        smpl = SMPL()
        return smpl
    except Exception as e:
        print(f"SMPL加载失败: {e}")
        return None


def generate_mesh_from_smpl(smpl, smpl_param):
    """从SMPL参数生成mesh顶点"""
    try:
        pose = torch.FloatTensor(smpl_param['pose']).view(1, -1)
        shape = torch.FloatTensor(smpl_param['shape']).view(1, -1)
        
        mesh_coord, joint_coord = smpl.layer['neutral'](pose, shape)
        
        return mesh_coord.numpy().reshape(-1, 3), joint_coord.numpy().reshape(-1, 3)
    except Exception as e:
        return None, None


def extract_features_for_subject(subject_num, annot_path, output_dir, smpl=None):
    """提取单个subject的特征"""
    subject_str = str(subject_num)
    print(f"\n处理 Subject: S{subject_num}")
    
    # 加载数据文件
    data_file = os.path.join(annot_path, f'Human36M_subject{subject_num}_data.json')
    joint_file = os.path.join(annot_path, f'Human36M_subject{subject_num}_joint_3d.json')
    smpl_file = os.path.join(annot_path, f'Human36M_subject{subject_num}_smpl_param.json')
    
    if not os.path.exists(data_file):
        print(f"  数据文件不存在: {data_file}")
        return
    
    print(f"  加载数据文件...")
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    print(f"  加载关节文件...")
    with open(joint_file, 'r') as f:
        joints_data = json.load(f)
    
    print(f"  加载SMPL参数文件...")
    with open(smpl_file, 'r') as f:
        smpl_data = json.load(f)
    
    images = data['images']
    print(f"  图像数量: {len(images)}")
    
    # 按视频分组
    videos = {}
    for img in images:
        # 视频ID = subject_action_subaction_camera
        video_id = f"s_{img['subject']:02d}_act_{img['action_idx']:02d}_subact_{img['subaction_idx']:02d}_ca_{img['cam_idx']:02d}"
        
        if video_id not in videos:
            videos[video_id] = {
                'frames': [],
                'action_idx': img['action_idx'],
                'action_name': img['action_name'],
                'subject': img['subject']
            }
        
        videos[video_id]['frames'].append({
            'frame_idx': img['frame_idx'],
            'action_idx': img['action_idx'],
            'subaction_idx': img['subaction_idx']
        })
    
    print(f"  视频数量: {len(videos)}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f'features_S{subject_num}.h5')
    
    # 创建HDF5文件
    h5f = h5py.File(output_file, 'w')
    
    saved_count = 0
    for video_id, video_info in tqdm(videos.items(), desc=f"S{subject_num}"):
        frames = sorted(video_info['frames'], key=lambda x: x['frame_idx'])
        
        if len(frames) < 16:  # 至少需要16帧
            continue
        
        # 提取关节坐标
        joints_list = []
        mesh_list = []
        
        action_idx = str(video_info['action_idx'])
        subaction_idx = str(frames[0]['subaction_idx'])
        
        # 采样：每隔几帧取一个
        sample_rate = max(1, len(frames) // 64)  # 最多64帧
        sampled_frames = frames[::sample_rate][:64]
        
        for frame_info in sampled_frames:
            frame_idx = str(frame_info['frame_idx'])
            
            try:
                # 获取关节坐标
                joint_3d = joints_data[action_idx][subaction_idx][frame_idx]
                joint_3d = np.array(joint_3d, dtype=np.float32)
                
                # 获取SMPL参数并生成mesh
                if smpl is not None:
                    try:
                        smpl_param = smpl_data[action_idx][subaction_idx][frame_idx]
                        mesh_coord, smpl_joint = generate_mesh_from_smpl(smpl, smpl_param)
                        if mesh_coord is not None:
                            mesh_list.append(mesh_coord)
                        else:
                            mesh_list.append(np.zeros((6890, 3), dtype=np.float32))
                    except:
                        mesh_list.append(np.zeros((6890, 3), dtype=np.float32))
                else:
                    mesh_list.append(np.zeros((6890, 3), dtype=np.float32))
                
                # 调整关节数量到24（SMPL标准）
                if joint_3d.shape[0] == 17:
                    # H36M有17个关节，扩展到24个
                    joint_24 = np.zeros((24, 3), dtype=np.float32)
                    joint_24[:17] = joint_3d
                    joints_list.append(joint_24)
                else:
                    joints_list.append(joint_3d[:24])
                    
            except KeyError:
                continue
        
        if len(joints_list) < 8:  # 至少8帧
            continue
        
        # 保存到HDF5
        joints_array = np.stack(joints_list)  # (T, 24, 3)
        mesh_array = np.stack(mesh_list) if mesh_list else np.zeros((len(joints_list), 6890, 3))
        
        grp = h5f.create_group(video_id)
        grp.create_dataset('joints', data=joints_array)
        grp.create_dataset('mesh', data=mesh_array)
        grp.attrs['action_label'] = video_info['action_idx'] - 2  # action_idx从2开始
        grp.attrs['action_name'] = video_info['action_name']
        grp.attrs['subject'] = video_info['subject']
        grp.attrs['num_frames'] = len(joints_array)
        
        saved_count += 1
    
    h5f.close()
    print(f"  保存了 {saved_count} 个视频序列到 {output_file}")
    
    return saved_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', type=str, default='S9,S11', help='Subject列表，逗号分隔')
    parser.add_argument('--output_dir', type=str, default='../action_recognition/features')
    args = parser.parse_args()
    
    annot_path = os.path.join(project_root, 'data', 'Human36M', 'annotations')
    output_dir = os.path.join(project_root, args.output_dir.replace('..', '').lstrip('/\\'))
    
    print("=" * 60)
    print("从JSON提取特征（不需要图像）")
    print("=" * 60)
    print(f"注释目录: {annot_path}")
    print(f"输出目录: {output_dir}")
    
    # 加载SMPL（用于生成mesh）
    print("\n加载SMPL模型...")
    smpl = load_smpl_layer()
    if smpl:
        print("✓ SMPL加载成功")
    else:
        print("⚠ SMPL加载失败，mesh将使用零值")
    
    # 处理每个subject
    subjects = args.subjects.split(',')
    total = 0
    
    for subject in subjects:
        subject_num = int(subject.replace('S', ''))
        count = extract_features_for_subject(subject_num, annot_path, output_dir, smpl)
        if count:
            total += count
    
    print("\n" + "=" * 60)
    print(f"特征提取完成！共 {total} 个视频序列")
    print(f"保存到: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
