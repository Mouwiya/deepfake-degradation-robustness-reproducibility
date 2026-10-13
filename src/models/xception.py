from __future__ import annotations

import timm
import torch.nn as nn


def create_xception(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Create the primary Xception detector used in the controlled study.

    The project uses timm's ``legacy_xception`` implementation with
    ImageNet-pretrained weights when requested. Architecture remains identical
    across all training conditions; only degradation augmentation changes.
    """
    return timm.create_model(
        "legacy_xception",
        pretrained=pretrained,
        num_classes=num_classes,
    )
