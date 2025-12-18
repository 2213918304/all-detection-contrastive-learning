# 四分支对比学习摔倒检测

基于人体姿态的摔倒检测系统，使用四分支对比学习提取隐空间特征，通过内积实现无监督摔倒检测。

## 方法

### 四分支对比学习架构
- **第一行**：原始 vs 平移旋转增广 → 拉近（3D空间增广）
- **第二行**：原始 vs 负样本 → 推远（不同人特征分开）
- **第三行**：joints特征 vs mesh特征 → 多模态对齐
- **第四行**：原始 vs 动作变化增广 → 拉近

### 摔倒检测
- 滑动窗口提取序列特征
- 相邻窗口做内积
- 内积突然下降 = 姿态突变 = 摔倒

## 使用方法

### 训练
```bash
cd action_recognition
python scripts/train_four_branch.py --batch_size 8 --num_epochs 50 --gpu 0
```

### 摔倒检测
```bash
python scripts/fall_detection_inner_product.py --checkpoint checkpoints/checkpoint_four_branch_best.pth
```

## 文件结构
```
action_recognition/
├── config_fall_detection.py    # 配置文件
├── data/
│   ├── dataset.py              # 数据集
│   └── four_branch_dataset.py  # 四分支数据增广
├── models/
│   ├── fusion_module.py        # 特征融合
│   └── full_model_with_decoder.py  # 完整模型
├── losses/
│   └── four_branch_loss.py     # 四分支对比损失
├── scripts/
│   ├── train_four_branch.py    # 训练脚本
│   └── fall_detection_inner_product.py  # 内积检测
└── docs/
    └── 工作报告_四分支对比学习.md
```

## 依赖
- PyTorch
- NumPy
- scikit-learn
- matplotlib
- tqdm

## 基于
- [I2L-MeshNet](https://github.com/mks0601/I2L-MeshNet_RELEASE) - 人体姿态估计
