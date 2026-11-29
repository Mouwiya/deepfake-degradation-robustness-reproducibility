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


MANIPULATIONS = {
    "original": Path("original_sequences/youtube"),
    "Deepfakes": Path("manipulated_sequences/Deepfakes"),
    "Face2Face": Path("manipulated_sequences/Face2Face"),
    "FaceSwap": Path("manipulated_sequences/FaceSwap"),
    "NeuralTextures": Path("manipulated_sequences/NeuralTextures"),
}

FIELDNAMES = [
    "compression",
    "manipulation",
    "video_id",
    "video_path",
    "frame_index",
    "timestamp_sec",
    "status",
    "score",
    "crop_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch FF++ face preprocessing with resumable per-video outputs."
    )
    parser.add_argument("--root", type=Path, default=Path("data/raw/faceforensics"))
    parser.add_argument("--compression", choices=["c23", "c40"], default="c23")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--output", type=Path, default=Path("data/faces"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/metadata/ffpp_face_extraction.csv"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of videos for smoke testing.",
    )
    return parser.parse_args()


def iter_videos(root: Path, compression: str):
    for manipulation, relative in MANIPULATIONS.items():
        directory = root / relative / compression / "videos"
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.mp4")):
            yield manipulation, path


def failure_row(compression: str, manipulation: str, video: Path, status: str) -> dict[str, object]:
    return {
        "compression": compression,
        "manipulation": manipulation,
        "video_id": video.stem,
        "video_path": str(video),
        "frame_index": "",
        "timestamp_sec": "",
        "status": status,
        "score": "",
        "crop_path": "",
    }


def process_video(
    detector: InsightFaceDetector,
    video: Path,
    manipulation: str,
    compression: str,
    output_root: Path,
    num_frames: int,
    margin: float,
) -> tuple[list[dict[str, object]], bool]:
    """Process one video and return buffered metadata rows.

    Rows are buffered in memory and written only after the whole video finishes,
    preventing an interruption mid-video from leaving a half-written successful
    record set in the metadata CSV.
    """
    out_dir = output_root / compression / manipulation / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        frames = sample_uniform_frames(video, num_frames)
    except Exception as exc:
        return [failure_row(compression, manipulation, video, f"video-read-failed:{type(exc).__name__}")], False

    if not frames:
        return [failure_row(compression, manipulation, video, "no-frames")], False

    rows: list[dict[str, object]] = []
    video_ok = True
    try:
        for item in frames:
            detections = detector.detect(item.image_bgr)
            if not detections:
                status = "no-face"
                score = ""
                crop_path_str = ""
            else:
                best = detections[0]
                x1, y1, x2, y2 = expand_bbox(best.bbox_xyxy, item.image_bgr.shape, margin)
                crop = item.image_bgr[y1:y2, x1:x2]
                crop_path = out_dir / f"frame_{item.frame_index:06d}.jpg"
                ok = crop.size > 0 and cv2.imwrite(str(crop_path), crop)
                status = "ok" if ok else "crop-write-failed"
                score = f"{best.score:.6f}"
                crop_path_str = str(crop_path) if ok else ""
                if not ok:
                    video_ok = False

            rows.append(
                {
                    "compression": compression,
                    "manipulation": manipulation,
                    "video_id": video.stem,
                    "video_path": str(video),
                    "frame_index": item.frame_index,
                    "timestamp_sec": f"{item.timestamp_sec:.6f}",
                    "status": status,
                    "score": score,
                    "crop_path": crop_path_str,
                }
            )
    except Exception as exc:
        return [failure_row(compression, manipulation, video, f"processing-failed:{type(exc).__name__}")], False

    # Missing a face on an individual sampled frame is recorded but does not make
    # the video incomplete. The usable frames remain valid training/eval inputs.
    return rows, video_ok


def main() -> int:
    args = parse_args()
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    videos = list(iter_videos(args.root, args.compression))
    if args.limit is not None:
        videos = videos[: args.limit]

    print(f"Videos discovered: {len(videos)}")
    print("Initializing InsightFace detector...")
    detector = InsightFaceDetector()

    write_header = not args.metadata.exists() or args.metadata.stat().st_size == 0
    processed = 0
    skipped = 0
    failed = 0

    with args.metadata.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()

        for manipulation, video in videos:
            out_dir = args.output / args.compression / manipulation / video.stem
            done_marker = out_dir / ".complete"
            if done_marker.exists():
                skipped += 1
                continue

            rows, video_ok = process_video(
                detector=detector,
                video=video,
                manipulation=manipulation,
                compression=args.compression,
                output_root=args.output,
                num_frames=args.num_frames,
                margin=args.margin,
            )
            writer.writerows(rows)
            handle.flush()

            if video_ok:
                done_marker.touch()
            else:
                failed += 1

            processed += 1
            if processed % 25 == 0:
                print(
                    f"Processed {processed}/{len(videos)} | skipped {skipped} | failed {failed}"
                )

    print(f"Finished | processed={processed} | skipped={skipped} | failed={failed}")
    print(f"Metadata: {args.metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
