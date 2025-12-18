"""
损失函数模块
"""

from .classification_loss import ClassificationLoss
from .contrastive_loss import ContrastiveLoss, SupConLoss
from .regularization_loss import RegularizationLoss
from .alignment_loss import MultiModalAlignmentLoss
from .combined_loss import CombinedLoss
from .contrastive_recon_loss import ContrastiveReconstructionLoss
from .four_branch_loss import FourBranchContrastiveLoss

__all__ = [
    'ClassificationLoss',
    'ContrastiveLoss',
    'SupConLoss',
    'RegularizationLoss',
    'MultiModalAlignmentLoss',
    'CombinedLoss',
    'ContrastiveReconstructionLoss',
    'FourBranchContrastiveLoss'
]
