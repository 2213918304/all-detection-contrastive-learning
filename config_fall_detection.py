"""
摔倒检测专用配置文件
编码器-解码器架构 + 重建损失 + 分类
"""

import os
from easydict import EasyDict as edict

cfg = edict()

# ============== 项目路径 ==============
cfg.ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
cfg.DATA_DIR = os.path.join(cfg.ROOT_DIR, '../data/Human36M')  # Human3.6M数据集
cfg.FEATURE_DIR = os.path.join(cfg.ROOT_DIR, 'features')
cfg.CHECKPOINT_DIR = os.path.join(cfg.ROOT_DIR, 'checkpoints')
cfg.LOG_DIR = os.path.join(cfg.ROOT_DIR, 'logs')
cfg.RESULT_DIR = os.path.join(cfg.ROOT_DIR, 'results')

# ============== 数据集配置 ==============
cfg.DATASET = edict()
cfg.DATASET.NAME = 'Human36M'  # 阶段1：用Human3.6M预训练
cfg.DATASET.NUM_CLASSES = 15  # 15类动作（不是摔倒检测）
cfg.DATASET.ACTION_CLASSES = [
    'Directions', 'Discussion', 'Eating', 'Greeting',
    'Phoning', 'Posing', 'Purchases', 'Sitting',
    'SittingDown', 'Smoking', 'TakingPhoto', 'Waiting',
    'Walking', 'WalkingDog', 'WalkingTogether'
]

# 序列参数
cfg.DATASET.SEQ_LENGTH = 16  # 每个序列的帧数
cfg.DATASET.STRIDE = 8  # 采样步长
cfg.DATASET.FPS = 50  # Human3.6M帧率

# 数据划分（使用完整的S9/S11数据）
# 原标准划分: TRAIN=['S1','S5','S6','S7','S8'], TEST=['S9','S11']
# 当前只有S9/S11完整，临时用S9训练，S11测试
cfg.DATASET.TRAIN_SUBJECTS = ['S9']
cfg.DATASET.TEST_SUBJECTS = ['S11']

# ============== 特征维度 ==============
cfg.FEATURE = edict()
cfg.FEATURE.NUM_JOINTS = 24  # SMPL关节数
cfg.FEATURE.NUM_VERTICES = 6890  # SMPL顶点数
cfg.FEATURE.JOINT_DIM = 3  # (x, y, z)
cfg.FEATURE.VERTEX_DIM = 3

# ============== 编码器配置 ==============
cfg.ENCODER = edict()
cfg.ENCODER.JOINT_DIM = 256  # 关节编码器输出
cfg.ENCODER.MESH_DIM = 256  # 网格编码器输出
cfg.ENCODER.FUSION_DIM = 512  # 融合后维度

# 时序编码器
cfg.ENCODER.TEMPORAL_TYPE = 'lstm'  # 'lstm' or 'transformer'
cfg.ENCODER.HIDDEN_DIM = 256
cfg.ENCODER.NUM_LAYERS = 2
cfg.ENCODER.DROPOUT = 0.3

# ============== 解码器配置（新增）==============
cfg.DECODER = edict()
cfg.DECODER.LATENT_DIM = 256  # 从编码器来的隐空间维度
cfg.DECODER.HIDDEN_DIM = 512  # 解码器隐藏层
cfg.DECODER.NUM_LAYERS = 3
cfg.DECODER.DROPOUT = 0.3

# 解码目标
cfg.DECODER.RECONSTRUCT_JOINTS = True  # 重建关节
cfg.DECODER.RECONSTRUCT_MESH = True  # 重建网格

# ============== 分类器配置 ==============
cfg.CLASSIFIER = edict()
cfg.CLASSIFIER.INPUT_DIM = 256  # 从编码器来
cfg.CLASSIFIER.HIDDEN_DIM = 128
cfg.CLASSIFIER.DROPOUT = 0.5

# ============== 训练配置 ==============
cfg.TRAIN = edict()
cfg.TRAIN.BATCH_SIZE = 16  # 摔倒数据较少，用小batch
cfg.TRAIN.NUM_EPOCHS = 200  # 训练更久
cfg.TRAIN.LEARNING_RATE = 5e-5  # 更小的学习率
cfg.TRAIN.WEIGHT_DECAY = 1e-4

# 学习率调度
cfg.TRAIN.LR_SCHEDULER = 'cosine'  # 'step', 'cosine', 'plateau'
cfg.TRAIN.LR_WARMUP_EPOCHS = 5  # warmup轮数
cfg.TRAIN.LR_MIN = 1e-6

# 优化器
cfg.TRAIN.OPTIMIZER = 'adamw'  # AdamW更稳定
cfg.TRAIN.GRAD_CLIP = 1.0

# 数据增强（摔倒检测需要更强的增强）
cfg.TRAIN.USE_AUGMENTATION = True
cfg.TRAIN.NOISE_STD = 0.02
cfg.TRAIN.ROTATION_RANGE = 15  # 度
cfg.TRAIN.SCALE_RANGE = (0.9, 1.1)
cfg.TRAIN.TEMPORAL_JITTER = True
cfg.TRAIN.HORIZONTAL_FLIP = True  # 左右翻转

# 处理类别不平衡
cfg.TRAIN.USE_CLASS_WEIGHT = True  # 使用类别权重
cfg.TRAIN.USE_OVERSAMPLING = True  # 对摔倒样本过采样
cfg.TRAIN.OVERSAMPLE_RATIO = 3  # 摔倒样本重复3次

# ============== 损失函数权重（关键！）==============
cfg.LOSS = edict()

# 主要损失
cfg.LOSS.CLASSIFICATION_WEIGHT = 0.0  # 分类损失（老师说不用分类器）
cfg.LOSS.RECONSTRUCTION_WEIGHT = 1e-7  # 重建损失（大幅降低！原始loss约1.6M，需要很小的权重）
cfg.LOSS.CONTRASTIVE_WEIGHT = 0.3  # 对比损失
cfg.LOSS.REGULARIZATION_WEIGHT = 0.1  # 正则化

# 重建损失细分
cfg.LOSS.JOINT_RECON_WEIGHT = 1.0  # 关节重建
cfg.LOSS.MESH_RECON_WEIGHT = 0.5  # 网格重建（权重小一些）

# 分类损失类型
cfg.LOSS.CLASSIFICATION_TYPE = 'focal'  # 'ce'(交叉熵) or 'focal'(Focal Loss)
cfg.LOSS.FOCAL_ALPHA = 0.25  # Focal Loss alpha
cfg.LOSS.FOCAL_GAMMA = 2.0  # Focal Loss gamma

# 重建损失类型
cfg.LOSS.JOINT_RECON_TYPE = 'mse'  # 'mse', 'l1', 'smooth_l1'
cfg.LOSS.MESH_RECON_TYPE = 'chamfer'  # 'mse', 'chamfer'

# 对比学习
cfg.LOSS.CONTRASTIVE_TEMPERATURE = 0.07
cfg.LOSS.CONTRASTIVE_TYPE = 'supcon'  # 'contrastive', 'supcon', 'triplet'

# ============== 对比重建损失（5个Loss架构 - 旧版） ==============
# L4: 正样本对齐（原始-增广 拉近）
cfg.LOSS.POSITIVE_WEIGHT = 1.0  # 提高对比损失权重
# L5: 负样本推远（原始-负样本 推远）
cfg.LOSS.NEGATIVE_WEIGHT = 1.0  # 提高对比损失权重
# 负样本margin（用于margin loss）
# 欧氏距离时建议0.5-2.0（根据特征std调整）
# 当前latent std约0.04，所以margin设小一点
cfg.LOSS.NEGATIVE_MARGIN = 0.1
# 距离类型：'l1' 或 'l2'
cfg.LOSS.DISTANCE_TYPE = 'l2'

# ============== 四分支对比学习（老师设计的完整架构） ==============
# 第一行：平移旋转增广 - 拉近（物理空间接近 → 隐空间接近）
cfg.LOSS.SPATIAL_WEIGHT = 1.0
# 第二行：负样本 - 推远（不同人的特征分开）
# 使用上面的 NEGATIVE_WEIGHT 和 NEGATIVE_MARGIN
# 第三行：多模态对齐（joints特征 vs mesh特征）
cfg.LOSS.MODAL_WEIGHT = 0.5
# 第四行：动作变化增广 - 拉近（动作微变化 → 隐空间接近）
cfg.LOSS.ACTION_WEIGHT = 1.0

# ============== 对比学习优化参数 ==============
# 是否对特征进行L2归一化
# 注意：如果latent_mapper已经归一化了，这里就不要再归一化
cfg.LOSS.NORMALIZE_FEATURES = False  # 先关闭，用欧氏距离调试
# 温度参数（InfoNCE关键参数，越小对比越难，推荐0.07）
cfg.LOSS.TEMPERATURE = 0.07
# 是否使用InfoNCE损失（推荐开启，防止feature collapse）
cfg.LOSS.USE_INFONCE = True

# ============== 测试配置 ==============
cfg.TEST = edict()
cfg.TEST.BATCH_SIZE = 32
cfg.TEST.SAVE_PREDICTIONS = True
cfg.TEST.SAVE_VISUALIZATIONS = True

# 评估指标（摔倒检测关注的）
cfg.TEST.METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']
cfg.TEST.CONFUSION_MATRIX = True

# ============== 日志 ==============
cfg.LOG = edict()
cfg.LOG.PRINT_FREQ = 5
cfg.LOG.SAVE_FREQ = 10  # 每10轮保存一次
cfg.LOG.TENSORBOARD = True
cfg.LOG.WANDB = False

# ============== 其他 ==============
cfg.SEED = 42
cfg.NUM_WORKERS = 4
cfg.PIN_MEMORY = True
cfg.DEVICE = 'cuda'

# ============== I2L-MeshNet配置 ==============
cfg.I2L_MESHNET = edict()
cfg.I2L_MESHNET.CHECKPOINT = '../model_dump/snapshot_12.pth.tar'
cfg.I2L_MESHNET.FREEZE = True  # 冻结I2L-MeshNet权重


def get_config():
    """获取配置"""
    return cfg.copy()


def update_config(cfg, args):
    """根据命令行参数更新配置"""
    if hasattr(args, 'batch_size') and args.batch_size:
        cfg.TRAIN.BATCH_SIZE = args.batch_size
    if hasattr(args, 'learning_rate') and args.learning_rate:
        cfg.TRAIN.LEARNING_RATE = args.learning_rate
    if hasattr(args, 'num_epochs') and args.num_epochs:
        cfg.TRAIN.NUM_EPOCHS = args.num_epochs
    if hasattr(args, 'recon_weight') and args.recon_weight:
        cfg.LOSS.RECONSTRUCTION_WEIGHT = args.recon_weight
    return cfg


if __name__ == '__main__':
    config = get_config()
    print("=" * 60)
    print("摔倒检测配置信息")
    print("=" * 60)
    print(f"任务: {config.DATASET.NAME}")
    print(f"类别数: {config.DATASET.NUM_CLASSES}")
    print(f"类别: {config.DATASET.ACTION_CLASSES}")
    print(f"\n编码器:")
    print(f"  - 融合维度: {config.ENCODER.FUSION_DIM}")
    print(f"  - 隐藏维度: {config.ENCODER.HIDDEN_DIM}")
    print(f"\n解码器:")
    print(f"  - 重建关节: {config.DECODER.RECONSTRUCT_JOINTS}")
    print(f"  - 重建网格: {config.DECODER.RECONSTRUCT_MESH}")
    print(f"\n损失权重:")
    print(f"  - 分类: {config.LOSS.CLASSIFICATION_WEIGHT}")
    print(f"  - 重建: {config.LOSS.RECONSTRUCTION_WEIGHT}")
    print(f"    - 关节: {config.LOSS.JOINT_RECON_WEIGHT}")
    print(f"    - 网格: {config.LOSS.MESH_RECON_WEIGHT}")
    print(f"  - 对比: {config.LOSS.CONTRASTIVE_WEIGHT}")
    print(f"\n训练:")
    print(f"  - Batch size: {config.TRAIN.BATCH_SIZE}")
    print(f"  - Epochs: {config.TRAIN.NUM_EPOCHS}")
    print(f"  - Learning rate: {config.TRAIN.LEARNING_RATE}")
    print(f"  - 类别平衡: {config.TRAIN.USE_CLASS_WEIGHT}")
    print(f"  - 过采样: {config.TRAIN.USE_OVERSAMPLING}")
    print("=" * 60)
