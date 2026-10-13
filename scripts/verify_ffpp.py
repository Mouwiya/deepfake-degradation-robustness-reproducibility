from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
COMPRESSIONS = ("c23", "c40")
MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


@dataclass(frozen=True)
class Subset:
    label: str
    manipulation: str
    compression: str
    directory: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the expected FaceForensics++ video subsets and write an inventory CSV."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw/faceforensics"),
        help="FaceForensics++ dataset root (default: data/raw/faceforensics)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/metadata/ffpp_inventory.csv"),
        help="Inventory CSV output path.",
    )
    parser.add_argument(
        "--probe-video",
        action="store_true",
        help="Open each video with OpenCV and confirm that at least one frame can be read.",
    )
    return parser.parse_args()


def expected_subsets(root: Path) -> list[Subset]:
    subsets: list[Subset] = []

    for compression in COMPRESSIONS:
        subsets.append(
            Subset(
                label="real",
                manipulation="original",
                compression=compression,
                directory=root
                / "original_sequences"
                / "youtube"
                / compression
                / "videos",
            )
        )

        for manipulation in MANIPULATIONS:
            subsets.append(
                Subset(
                    label="fake",
                    manipulation=manipulation,
                    compression=compression,
                    directory=root
                    / "manipulated_sequences"
                    / manipulation
                    / compression
                    / "videos",
                )
            )

    return subsets


def iter_videos(directory: Path) -> Iterable[Path]:
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def probe_video(path: Path) -> tuple[bool, str]:
    try:
        import cv2
    except ImportError:
        return False, "opencv-not-installed"

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return False, "open-failed"

    ok, frame = capture.read()
    capture.release()

    if not ok or frame is None:
        return False, "frame-read-failed"

    return True, "ok"


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    output = args.output.resolve()

    print("=" * 72)
    print("FaceForensics++ dataset verification")
    print("=" * 72)
    print(f"Root:   {root}")
    print(f"Output: {output}")
    print(f"Probe:  {'enabled' if args.probe_video else 'disabled'}")
    print()

    output.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    missing_directories = 0
    zero_byte_files = 0
    probe_failures = 0
    total_bytes = 0

    for subset in expected_subsets(root):
        if not subset.directory.exists():
            missing_directories += 1
            print(
                f"MISSING | {subset.compression:3s} | "
                f"{subset.manipulation:15s} | {subset.directory}"
            )
            continue

        videos = list(iter_videos(subset.directory))
        subset_bytes = 0
        subset_bad = 0

        for video in videos:
            size_bytes = video.stat().st_size
            total_bytes += size_bytes
            subset_bytes += size_bytes

            status = "ok"
            readable: bool | None = None

            if size_bytes == 0:
                zero_byte_files += 1
                subset_bad += 1
                status = "zero-byte"

            if args.probe_video and size_bytes > 0:
                readable, probe_status = probe_video(video)
                if not readable:
                    probe_failures += 1
                    subset_bad += 1
                    status = probe_status

            rows.append(
                {
                    "label": subset.label,
                    "manipulation": subset.manipulation,
                    "compression": subset.compression,
                    "video_id": video.stem,
                    "path": video.relative_to(root).as_posix(),
                    "size_bytes": size_bytes,
                    "readable": "" if readable is None else int(readable),
                    "status": status,
                }
            )

        print(
            f"FOUND   | {subset.compression:3s} | {subset.manipulation:15s} | "
            f"videos={len(videos):5d} | size={subset_bytes / 1024**3:7.2f} GiB | "
            f"bad={subset_bad}"
        )

    fieldnames = [
        "label",
        "manipulation",
        "compression",
        "video_id",
        "path",
        "size_bytes",
        "readable",
        "status",
    ]

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Summary")
    print("-" * 72)
    print(f"Indexed videos:      {len(rows)}")
    print(f"Total size:          {total_bytes / 1024**3:.2f} GiB")
    print(f"Missing directories: {missing_directories}")
    print(f"Zero-byte files:     {zero_byte_files}")
    if args.probe_video:
        print(f"Probe failures:      {probe_failures}")
    print(f"Inventory written:   {output}")

    if not root.exists():
        print("\nERROR: dataset root does not exist.", file=sys.stderr)
        return 2

    if zero_byte_files or probe_failures:
        print("\nERROR: corrupt/unreadable files were detected.", file=sys.stderr)
        return 3

    # Missing directories are expected during staged acquisition, so they are
    # reported but do not fail the command.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
