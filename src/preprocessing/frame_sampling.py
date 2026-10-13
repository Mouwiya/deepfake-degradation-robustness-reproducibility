from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class SampledFrame:
    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray


def uniform_frame_indices(frame_count: int, num_frames: int) -> list[int]:
    """Return deterministic, uniformly spaced frame indices.

    The first and last valid frames are included when possible. If the video
    contains fewer frames than requested, duplicate indices are avoided and all
    available positions are returned.
    """
    if frame_count <= 0:
        return []
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")

    count = min(frame_count, num_frames)
    indices = np.linspace(0, frame_count - 1, num=count, dtype=np.int64)
    return np.unique(indices).astype(int).tolist()


def sample_uniform_frames(video_path: str | Path, num_frames: int = 16) -> list[SampledFrame]:
    """Decode uniformly spaced frames from a video with OpenCV."""
    video_path = Path(video_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 0.0

    indices = uniform_frame_indices(frame_count, num_frames)
    sampled: list[SampledFrame] = []

    for frame_index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            continue

        timestamp_sec = frame_index / fps if fps > 0 else 0.0
        sampled.append(
            SampledFrame(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                image_bgr=frame,
            )
        )

    capture.release()
    return sampled
