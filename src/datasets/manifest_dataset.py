from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.degradation import down_up_sample

# timm legacy_xception weights are ported from the Keras/TF recipe and use
# [-1, 1] scaling, equivalent to mean=0.5 and std=0.5 per channel.
XCEPTION_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
XCEPTION_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


class FFPPManifestDataset(Dataset):
    """Logical-frame FF++ dataset backed by the split-aware crop manifest.

    For training with more than one compression, c23/c40 are treated as
    alternative degradations of the *same c23-anchored logical frame*, not as
    extra samples. This keeps the number of training examples and optimizer
    steps exactly identical across all three training conditions.

    The dataset preserves a composite ``video_key`` so video-level aggregation
    never merges the same source pair across manipulation methods. Python's
    worker-local RNG is seeded by the DataLoader worker initializer.
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        split: str,
        compressions: Sequence[str],
        resolution_choices: Sequence[int] = (224,),
        training: bool = False,
        horizontal_flip_prob: float = 0.0,
    ) -> None:
        self.manifest_csv = Path(manifest_csv)
        self.split = split
        self.compressions = tuple(str(x) for x in compressions)
        self.resolution_choices = tuple(int(x) for x in resolution_choices)
        self.training = training
        self.horizontal_flip_prob = float(horizontal_flip_prob)

        if not self.compressions:
            raise ValueError("compressions cannot be empty")
        if not self.resolution_choices:
            raise ValueError("resolution_choices cannot be empty")

        selected_rows: list[dict[str, str]] = []
        allowed = set(self.compressions)
        with self.manifest_csv.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("split") != split:
                    continue
                if row.get("compression") not in allowed:
                    continue
                selected_rows.append(row)

        if not selected_rows:
            raise ValueError(
                f"No manifest rows for split={split!r}, compressions={list(self.compressions)!r}"
            )

        grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
        for row in selected_rows:
            key = (row["manipulation"], row["video_id"], row["frame_index"])
            grouped[key].append(row)

        self.items: list[list[dict[str, str]]] = []
        self.rows: list[dict[str, str]] = []
        preferred = self.compressions[0]
        for key in sorted(grouped):
            candidates = sorted(
                grouped[key], key=lambda row: self.compressions.index(row["compression"])
            )
            representative = next(
                (row for row in candidates if row["compression"] == preferred), None
            )
            # During multi-compression training, anchor the logical training set
            # strictly to preferred (c23) rows. c40-only keys are not extra data.
            if self.training and len(self.compressions) > 1 and representative is None:
                continue
            if representative is None:
                representative = candidates[0]
            self.items.append(candidates)
            self.rows.append(representative)

        if not self.items:
            raise ValueError("No logical frames remain after applying the training anchor policy")

    def __len__(self) -> int:
        return len(self.items)

    def _choose_row(self, index: int) -> dict[str, str]:
        candidates = self.items[index]
        if self.training and len(candidates) > 1:
            return random.choice(candidates)
        return candidates[0]

    def _choose_resolution(self) -> int:
        if self.training and len(self.resolution_choices) > 1:
            return random.choice(self.resolution_choices)
        return self.resolution_choices[0]

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self._choose_row(index)
        crop_path = Path(row["crop_path"])
        image = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read crop: {crop_path}")

        target_resolution = self._choose_resolution()
        image = down_up_sample(image, target_resolution=target_resolution, output_size=224)

        if self.training and self.horizontal_flip_prob > 0.0:
            if random.random() < self.horizontal_flip_prob:
                image = cv2.flip(image, 1)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = (image - XCEPTION_MEAN) / XCEPTION_STD
        image = np.transpose(image, (2, 0, 1)).copy()

        manipulation = row["manipulation"]
        video_id = row["video_id"]
        return {
            "image": torch.from_numpy(image),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "video_id": video_id,
            "video_key": f"{manipulation}::{video_id}",
            "manipulation": manipulation,
            "compression": row["compression"],
            "resolution": target_resolution,
            "crop_path": str(crop_path),
        }
