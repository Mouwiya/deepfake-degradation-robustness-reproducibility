from __future__ import annotations

import argparse
import csv
from pathlib import Path

EXPECTED_VIDEOS = 518
EXPECTED_REAL = 178
EXPECTED_FAKE = 340


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a manifest for the official Celeb-DF v2 test set.")
    parser.add_argument("--root", type=Path, default=Path("data/raw/celebdf_v2"))
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata/celebdf_face_extraction.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/celebdf_v2_manifest.csv"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.metadata.exists():
        raise SystemExit(f"Missing preprocessing metadata: {args.metadata}")

    fieldnames = [
        "split", "label", "compression", "manipulation", "video_id", "frame_index", "crop_path",
    ]
    seen: set[tuple[str, str, str, str]] = set()
    rows: list[dict[str, object]] = []

    with args.metadata.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("dataset") != "celebdf_v2" or row.get("status") != "ok":
                continue
            crop_path = row.get("crop_path", "")
            if not crop_path:
                continue
            category = row.get("category", "")
            label = int(row.get("label", "1"))
            manipulation = "original" if label == 0 else "Celeb-synthesis"
            key = (category, row.get("video_id", ""), row.get("frame_index", ""), crop_path)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "split": "test",
                "label": label,
                "compression": "native",
                "manipulation": manipulation,
                "video_id": f"{category}__{row.get('video_id', '')}",
                "frame_index": row.get("frame_index", ""),
                "crop_path": crop_path,
            })

    if not rows:
        raise SystemExit("No usable Celeb-DF v2 face crops found.")

    videos = {(str(row["manipulation"]), str(row["video_id"])) for row in rows}
    real = len({vid for manip, vid in videos if manip == "original"})
    fake = len({vid for manip, vid in videos if manip != "original"})

    problems: list[str] = []
    if len(videos) != EXPECTED_VIDEOS:
        problems.append(f"videos={len(videos)} expected={EXPECTED_VIDEOS}")
    if real != EXPECTED_REAL:
        problems.append(f"real={real} expected={EXPECTED_REAL}")
    if fake != EXPECTED_FAKE:
        problems.append(f"fake={fake} expected={EXPECTED_FAKE}")
    if problems:
        raise SystemExit(
            "Celeb-DF manifest is incomplete; refusing to write a partial external-test manifest:\n  "
            + "\n  ".join(problems)
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifest: {args.output}")
    print(f"Frames:   {len(rows)}")
    print(f"Videos:   {len(videos)} (real={real}, fake={fake})")
    print("Status:   COMPLETE OFFICIAL TEST SET")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
