import torch
from torch import Tensor
from torch.nn import functional as F


def segmentation_loss(
    real: Tensor, virtual: Tensor, target: Tensor,
    lambda_r: float = 1.0, lambda_v: float = 1.0,
) -> Tensor:
    """Use integer anatomical labels with shape [B,H,W] or [B,1,H,W]."""
    if target.ndim == 4 and target.size(1) == 1:
        target = target.squeeze(1)
    if real.ndim != 4 or virtual.ndim != 4:
        raise ValueError("Expected real and virtual logits in BCHW format.")
    if target.shape != real[:, 0].shape or target.shape != virtual[:, 0].shape:
        raise ValueError("Each pixel must have one target and both sets of logits.")
    if target.is_floating_point() or target.is_complex():
        raise ValueError("Expected integer class indices.")
    target = target.long()

    real_ce = F.cross_entropy(real, target)
    # Restrict both the pseudo-label search and its softmax to virtual channels.
    nearest_virtual = virtual.detach().argmax(dim=1)
    virtual_ce = F.cross_entropy(virtual, nearest_virtual)

    prob = real.softmax(dim=1, dtype=torch.float32)
    labels = F.one_hot(target, num_classes=real.size(1)).movedim(-1, 1)
    axes = (0, 2, 3)
    intersection = (prob * labels).sum(dim=axes)
    mass = prob.sum(dim=axes) + labels.sum(dim=axes)
    smooth = 1e-5
    dice = 1 - ((2 * intersection + smooth) / (mass + smooth)).mean()
    return dice + lambda_r * real_ce + lambda_v * virtual_ce
