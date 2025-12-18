"""
调试数据加载问题 - 详细版
"""
import sys
import os
import json

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'main'))
sys.path.insert(0, os.path.join(project_root, 'common'))

print(f"项目根目录: {project_root}")

annot_path = os.path.join(project_root, 'data', 'Human36M', 'annotations')

# 检查S9数据文件内容
print("\n=== 检查S9数据文件内容 ===")
s9_data_file = os.path.join(annot_path, 'Human36M_subject9_data.json')

if os.path.exists(s9_data_file):
    print(f"文件大小: {os.path.getsize(s9_data_file):,} bytes")
    
    with open(s9_data_file, 'r') as f:
        data = json.load(f)
    
    print(f"JSON keys: {data.keys()}")
    
    if 'images' in data:
        print(f"  images数量: {len(data['images'])}")
        if len(data['images']) > 0:
            print(f"  第一个image: {data['images'][0]}")
    
    if 'annotations' in data:
        print(f"  annotations数量: {len(data['annotations'])}")
        if len(data['annotations']) > 0:
            print(f"  第一个annotation: {data['annotations'][0]}")
else:
    print(f"文件不存在: {s9_data_file}")

# 检查camera文件
print("\n=== 检查S9 camera文件 ===")
s9_cam_file = os.path.join(annot_path, 'Human36M_subject9_camera.json')

if os.path.exists(s9_cam_file):
    with open(s9_cam_file, 'r') as f:
        cam_data = json.load(f)
    print(f"Camera keys: {cam_data.keys()}")
    for k in list(cam_data.keys())[:3]:
        print(f"  {k}: {type(cam_data[k])}")
else:
    print(f"文件不存在: {s9_cam_file}")

# 尝试用COCO加载
print("\n=== 用COCO API加载 ===")
try:
    from pycocotools.coco import COCO
    
    db = COCO()
    with open(s9_data_file, 'r') as f:
        annot = json.load(f)
    
    for k, v in annot.items():
        db.dataset[k] = v
    
    print(f"db.dataset keys: {db.dataset.keys()}")
    
    db.createIndex()
    
    print(f"db.anns 数量: {len(db.anns)}")
    print(f"db.imgs 数量: {len(db.imgs)}")
    
    if len(db.anns) > 0:
        first_ann = list(db.anns.values())[0]
        print(f"第一个annotation: {first_ann}")
    
except Exception as e:
    print(f"COCO加载失败: {e}")
    import traceback
    traceback.print_exc()

# 检查图像目录
print("\n=== 检查图像目录 ===")
img_dir = os.path.join(project_root, 'data', 'Human36M', 'images')
print(f"图像目录: {img_dir}")
print(f"目录存在: {os.path.exists(img_dir)}")

if os.path.exists(img_dir):
    contents = os.listdir(img_dir)
    print(f"内容数量: {len(contents)}")
    if len(contents) > 0:
        print(f"前5个: {contents[:5]}")
    else:
        print("图像目录为空！这就是datalist为空的原因！")
else:
    print("图像目录不存在！需要下载Human3.6M图像！")

# 检查示例图像路径
print("\n=== 检查示例图像 ===")
example_path = os.path.join(img_dir, 's_09_act_02_subact_01_ca_01', 's_09_act_02_subact_01_ca_01_000001.jpg')
print(f"示例路径: {example_path}")
print(f"存在: {os.path.exists(example_path)}")

print("\n=== 调试完成 ===")
