from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import cv2
import torch
from torch.utils.data import Dataset


class FaceCropDataset(Dataset):
    """Frame-level dataset backed by face-extraction metadata.

    Rows with status other than ``ok`` are excluded. Labels are binary:
    original=0 and manipulated=1. Video identifiers are preserved for later
    video-level probability aggregation.
    """

    def __init__(
        self,
        metadata_csv: str | Path,
        transform: Callable | None = None,
        allowed_video_ids: set[str] | None = None,
        compression: str | None = None,
    ) -> None:
        self.metadata_csv = Path(metadata_csv)
        self.transform = transform
        self.rows: list[dict[str, str]] = []

        with self.metadata_csv.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") != "ok":
                    continue
                if compression is not None and row.get("compression") != compression:
                    continue
                video_id = row.get("video_id", "")
                if allowed_video_ids is not None and video_id not in allowed_video_ids:
                    continue
                crop_path = row.get("crop_path", "")
                if not crop_path:
                    continue
                self.rows.append(row)

        if not self.rows:
            raise ValueError(f"No usable face crops found in {self.metadata_csv}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = Path(row["crop_path"])
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Failed to read crop: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image)

        label = 0 if row.get("manipulation") == "original" else 1
        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "video_id": row.get("video_id", ""),
            "manipulation": row.get("manipulation", ""),
            "compression": row.get("compression", ""),
            "path": str(path),
        }
