from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.face_detection import InsightFaceDetector, expand_bbox
from src.preprocessing.frame_sampling import sample_uniform_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract face crops from one FF++ video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--output", type=Path, default=Path("data/faces"))
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata/face_extraction_sample.csv"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detector = InsightFaceDetector()
    frames = sample_uniform_frames(args.video, args.num_frames)

    output_dir = args.output / args.video.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for item in frames:
        detections = detector.detect(item.image_bgr)
        if not detections:
            rows.append({
                "video": str(args.video),
                "frame_index": item.frame_index,
                "timestamp_sec": item.timestamp_sec,
                "status": "no-face",
                "score": "",
                "crop_path": "",
            })
            continue

        best = detections[0]
        x1, y1, x2, y2 = expand_bbox(best.bbox_xyxy, item.image_bgr.shape, args.margin)
        crop = item.image_bgr[y1:y2, x1:x2]
        crop_path = output_dir / f"frame_{item.frame_index:06d}.jpg"
        ok = crop.size > 0 and cv2.imwrite(str(crop_path), crop)

        rows.append({
            "video": str(args.video),
            "frame_index": item.frame_index,
            "timestamp_sec": item.timestamp_sec,
            "status": "ok" if ok else "crop-write-failed",
            "score": f"{best.score:.6f}",
            "crop_path": str(crop_path) if ok else "",
        })

    fieldnames = ["video", "frame_index", "timestamp_sec", "status", "score", "crop_path"]
    with args.metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ok_count = sum(row["status"] == "ok" for row in rows)
    print(f"Video:          {args.video}")
    print(f"Sampled frames: {len(frames)}")
    print(f"Face crops:     {ok_count}")
    print(f"Output:         {output_dir}")
    print(f"Metadata:       {args.metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
