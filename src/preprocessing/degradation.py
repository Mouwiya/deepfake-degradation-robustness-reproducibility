from __future__ import annotations

import random

import cv2
import numpy as np


SUPPORTED_RESOLUTIONS = (224, 160, 112)  # Frozen training choices; do not expand.


def down_up_sample(image_bgr: np.ndarray, target_resolution: int, output_size: int = 224) -> np.ndarray:
    """Simulate spatial information loss by downsampling then upsampling.

    The detector input remains fixed at ``output_size``. This isolates resolution
    degradation from architecture/input-shape changes.
    """
    if not isinstance(target_resolution, int) or not 1 <= target_resolution <= output_size:
        raise ValueError(f"Target resolution must be integer within [1, {output_size}]: {target_resolution}")
    if image_bgr.ndim != 3:
        raise ValueError("Expected HxWxC image")

    low = cv2.resize(image_bgr, (target_resolution, target_resolution), interpolation=cv2.INTER_AREA)
    if target_resolution == output_size:
        return low
    return cv2.resize(low, (output_size, output_size), interpolation=cv2.INTER_LINEAR)


def sample_training_resolution(mode: str, rng: random.Random | None = None) -> int:
    """Return the degradation resolution for a controlled training condition."""
    rng = rng or random
    if mode in {"standard", "compression_aware"}:
        return 224
    if mode == "compression_resolution_aware":
        return rng.choice(SUPPORTED_RESOLUTIONS)
    raise ValueError(f"Unknown training mode: {mode}")
