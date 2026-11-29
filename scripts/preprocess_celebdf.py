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
    parser = argparse.ArgumentParser(description="Preprocess official Celeb-DF v2 test videos.")
    parser.add_argument("--root", type=Path, default=Path("data/raw/celebdf_v2"))
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--output", type=Path, default=Path("data/faces/celebdf_v2"))
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata/celebdf_face_extraction.csv"))
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def resolve_video(root: Path, relative: str) -> Path:
    rel = Path(relative.replace("\\", "/"))
    direct = root / rel
    if direct.exists():
        return direct
    return root / rel.parent / "videos" / rel.name


def parse_test_list(path: Path) -> list[tuple[int, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        label, relative = line.split(maxsplit=1)
        if label not in {"0", "1"}:
            raise ValueError(f"Unexpected official label: {label}")
        rows.append((int(label), relative))
    return rows


def main() -> int:
    args = parse_args()
    test_list = args.root / "List_of_testing_videos.txt"
    if not test_list.exists():
        raise SystemExit(f"Missing official test list: {test_list}")

    entries = parse_test_list(test_list)
    if args.limit is not None:
        entries = entries[: args.limit]

    detector = InsightFaceDetector()
    args.output.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "dataset", "official_label", "label", "category", "video_id", "video_path",
        "frame_index", "timestamp_sec", "status", "score", "crop_path",
    ]
    existing_rows: list[dict[str, str]] = []
    if args.metadata.exists() and args.metadata.stat().st_size > 0:
        with args.metadata.open("r", newline="", encoding="utf-8") as handle:
            existing_rows = list(csv.DictReader(handle))

    new_rows: list[dict[str, object]] = []
    reprocessed_keys: set[tuple[str, str]] = set()
    processed = 0
    skipped = 0
    for official_label, relative in entries:
        video = resolve_video(args.root, relative)
        if not video.exists():
            raise FileNotFoundError(f"Listed Celeb-DF test video missing: {relative}")
        category = Path(relative.replace("\\", "/")).parts[0]
        video_id = Path(relative).stem
        out_dir = args.output / category / video_id
        done = out_dir / ".complete"
        if done.exists():
            skipped += 1
            continue

        reprocessed_keys.add((category, video_id))
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = sample_uniform_frames(video, args.num_frames)
        video_rows: list[dict[str, object]] = []
        video_ok = len(frames) > 0
        for item in frames:
            detections = detector.detect(item.image_bgr)
            status = "no-face"
            score = ""
            crop_path_str = ""
            if detections:
                best = detections[0]
                x1, y1, x2, y2 = expand_bbox(best.bbox_xyxy, item.image_bgr.shape, args.margin)
                crop = item.image_bgr[y1:y2, x1:x2]
                crop_path = out_dir / f"frame_{item.frame_index:06d}.jpg"
                ok = crop.size > 0 and cv2.imwrite(str(crop_path), crop)
                if ok:
                    status = "ok"
                    score = f"{best.score:.6f}"
                    crop_path_str = str(crop_path)
                else:
                    status = "crop-write-failed"
                    video_ok = False
            video_rows.append({
                "dataset": "celebdf_v2",
                "official_label": official_label,
                "label": 0 if official_label == 1 else 1,
                "category": category,
                "video_id": video_id,
                "video_path": str(video),
                "frame_index": item.frame_index,
                "timestamp_sec": f"{item.timestamp_sec:.6f}",
                "status": status,
                "score": score,
                "crop_path": crop_path_str,
            })
        if video_ok:
            done.touch()
        new_rows.extend(video_rows)
        processed += 1
        if processed % 25 == 0:
            print(f"Processed {processed}/{len(entries)} | skipped {skipped}")

    preserved = [
        row for row in existing_rows
        if row.get("dataset") != "celebdf_v2"
        or (row.get("category", ""), row.get("video_id", "")) not in reprocessed_keys
    ]

    with args.metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in preserved:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
        writer.writerows(new_rows)

    print(f"Finished | processed={processed} | skipped={skipped}")
    print(f"Metadata: {args.metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
