from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a split-aware FF++ face-crop manifest from extraction metadata."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/metadata/ffpp_face_extraction.csv"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/splits/ffpp_official"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/splits/ffpp_manifest.csv"),
    )
    return parser.parse_args()


def load_source_split_map(split_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for split in ("train", "val", "test"):
        path = split_dir / f"{split}.json"
        with path.open("r", encoding="utf-8") as handle:
            pairs = json.load(handle)
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"Unexpected split entry in {path}: {pair!r}")
            for source_id in pair:
                source_id = str(source_id)
                previous = mapping.get(source_id)
                if previous is not None and previous != split:
                    raise ValueError(
                        f"Source video {source_id} appears in both {previous} and {split}."
                    )
                mapping[source_id] = split
    return mapping


def infer_split(video_id: str, source_map: dict[str, str]) -> str | None:
    parts = video_id.split("_")
    if len(parts) == 1:
        return source_map.get(parts[0])
    component_splits = {source_map.get(part) for part in parts if part}
    if None in component_splits:
        return None
    if len(component_splits) != 1:
        raise ValueError(
            f"Manipulated video {video_id} crosses official splits: {component_splits}"
        )
    return next(iter(component_splits))


def main() -> int:
    args = parse_args()
    if not args.metadata.exists():
        raise SystemExit(f"Metadata not found: {args.metadata}")

    source_map = load_source_split_map(args.splits)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "split",
        "label",
        "compression",
        "manipulation",
        "video_id",
        "frame_index",
        "crop_path",
    ]

    unique_rows: dict[tuple[str, str, str, str], dict[str, object]] = {}
    skipped = 0
    duplicate_rows = 0

    with args.metadata.open("r", newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row.get("status") != "ok" or not row.get("crop_path"):
                continue
            video_id = row.get("video_id", "")
            split = infer_split(video_id, source_map)
            if split is None:
                skipped += 1
                continue

            manipulation = row.get("manipulation", "")
            compression = row.get("compression", "")
            frame_index = row.get("frame_index", "")
            key = (compression, manipulation, video_id, frame_index)
            record = {
                "split": split,
                "label": 0 if manipulation == "original" else 1,
                "compression": compression,
                "manipulation": manipulation,
                "video_id": video_id,
                "frame_index": frame_index,
                "crop_path": row.get("crop_path", ""),
            }
            if key in unique_rows:
                duplicate_rows += 1
            unique_rows[key] = record

    rows = sorted(
        unique_rows.values(),
        key=lambda r: (
            str(r["split"]),
            str(r["compression"]),
            str(r["manipulation"]),
            str(r["video_id"]),
            int(r["frame_index"]),
        ),
    )

    counts: Counter[tuple[str, str, str]] = Counter()
    with args.output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            counts[(str(row["split"]), str(row["compression"]), str(row["manipulation"]))] += 1

    print("=" * 72)
    print("FF++ split-aware face-crop manifest")
    print("=" * 72)
    print(f"Metadata: {args.metadata}")
    print(f"Output:   {args.output}")
    print(f"Rows:     {len(rows)}")
    print(f"De-duplicated metadata rows: {duplicate_rows}")
    print(f"Skipped unknown source IDs: {skipped}")
    print()
    for key in sorted(counts):
        split, compression, manipulation = key
        print(f"{split:5s} | {compression:3s} | {manipulation:15s} | frames={counts[key]:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
