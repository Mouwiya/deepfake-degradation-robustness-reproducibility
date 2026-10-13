from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    bbox_xyxy: tuple[int, int, int, int]
    score: float


class InsightFaceDetector:
    """Thin wrapper around InsightFace FaceAnalysis detection only.

    InsightFace is imported lazily so frame sampling and dataset verification do
    not depend on the face-detector stack. Only the detection module is loaded;
    recognition, age/gender, and landmarks are unnecessary for this study.
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        ctx_id: int = 0,
    ) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError(
                "InsightFace is not installed. Install the face-detection extras "
                "before running face extraction."
            ) from exc

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.app: Any = FaceAnalysis(
            name=model_name,
            allowed_modules=["detection"],
            providers=providers,
        )
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

    def detect(self, image_bgr: np.ndarray) -> list[FaceDetection]:
        faces = self.app.get(image_bgr)
        detections: list[FaceDetection] = []

        height, width = image_bgr.shape[:2]
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int).tolist()
            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            score = float(getattr(face, "det_score", 0.0))
            detections.append(FaceDetection((x1, y1, x2, y2), score))

        detections.sort(key=lambda item: item.score, reverse=True)
        return detections


def expand_bbox(
    bbox_xyxy: tuple[int, int, int, int],
    image_shape: tuple[int, ...],
    margin: float = 0.20,
) -> tuple[int, int, int, int]:
    """Expand a face box by a proportional margin while staying in bounds."""
    x1, y1, x2, y2 = bbox_xyxy
    height, width = image_shape[:2]
    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = int(round(box_w * margin / 2.0))
    pad_y = int(round(box_h * margin / 2.0))

    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )
