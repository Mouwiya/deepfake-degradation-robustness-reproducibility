from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
EXPECTED_FFPP_MANIFEST_VIDEOS = 10_000
EXPECTED_FFPP_MANIFEST_ROWS = 159_985
EXPECTED = {
    "c23": {
        "original": Path("original_sequences/youtube/c23/videos"),
        "Deepfakes": Path("manipulated_sequences/Deepfakes/c23/videos"),
        "Face2Face": Path("manipulated_sequences/Face2Face/c23/videos"),
        "FaceSwap": Path("manipulated_sequences/FaceSwap/c23/videos"),
        "NeuralTextures": Path("manipulated_sequences/NeuralTextures/c23/videos"),
    },
    "c40": {
        "original": Path("original_sequences/youtube/c40/videos"),
        "Deepfakes": Path("manipulated_sequences/Deepfakes/c40/videos"),
        "Face2Face": Path("manipulated_sequences/Face2Face/c40/videos"),
        "FaceSwap": Path("manipulated_sequences/FaceSwap/c40/videos"),
        "NeuralTextures": Path("manipulated_sequences/NeuralTextures/c40/videos"),
    },
}

CONFIGS = [
    Path("configs/standard.yaml"),
    Path("configs/compression_aware.yaml"),
    Path("configs/compression_resolution_aware.yaml"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check readiness for the FF++ robustness experiments.")
    parser.add_argument("--root", type=Path, default=Path("data/raw/faceforensics"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/ffpp_manifest.csv"))
    parser.add_argument("--faces", type=Path, default=Path("data/faces"))
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Require 1000 raw/preprocessed videos per subset and the audited full manifest.",
    )
    return parser.parse_args()


def count_videos(path: Path) -> int:
    return len(list(path.glob("*.mp4"))) if path.exists() else 0


def check_dataset(root: Path) -> tuple[bool, dict[str, int]]:
    print("\n[1/5] Raw FF++ videos")
    counts: dict[str, int] = {}
    ok = True
    for compression, groups in EXPECTED.items():
        for name, rel in groups.items():
            count = count_videos(root / rel)
            counts[f"{compression}:{name}"] = count
            status = "OK" if count > 0 else "MISSING"
            print(f"  {status:7s} {compression:3s} {name:15s} {count:5d}")
            ok &= count > 0
    return ok, counts


def check_splits() -> bool:
    print("\n[2/5] Official split files")
    expected = {"train": 720, "val": 140, "test": 140}
    ok = True
    import json

    for split, expected_sources in expected.items():
        path = Path(f"data/splits/ffpp_official/{split}.json")
        if not path.exists():
            print(f"  MISSING {path}")
            ok = False
            continue
        pairs = json.loads(path.read_text(encoding="utf-8"))
        source_ids = {item for pair in pairs for item in pair}
        good = len(source_ids) == expected_sources
        print(f"  {'OK' if good else 'BAD':7s} {split:5s} sources={len(source_ids)} expected={expected_sources}")
        ok &= good
    return ok


def check_faces(faces_root: Path) -> tuple[bool, dict[str, int]]:
    print("\n[3/5] Face preprocessing outputs")
    counts: dict[str, int] = {}
    ok = True
    for compression in ("c23", "c40"):
        for manipulation in ("original", *MANIPULATIONS):
            directory = faces_root / compression / manipulation
            completed = len(list(directory.glob("*/.complete"))) if directory.exists() else 0
            counts[f"{compression}:{manipulation}"] = completed
            status = "OK" if completed > 0 else "MISSING"
            print(f"  {status:7s} {compression:3s} {manipulation:15s} completed={completed:4d}")
            ok &= completed > 0
    jpgs = len(list(faces_root.rglob("*.jpg"))) if faces_root.exists() else 0
    print(f"  total face crops: {jpgs}")
    return ok and jpgs > 0, counts


def check_manifest(path: Path, require_complete: bool = False) -> bool:
    print("\n[4/5] Split-aware manifest")
    if not path.exists():
        print(f"  MISSING {path}")
        return False
    counts = Counter()
    labels = Counter()
    video_groups: set[tuple[str, str, str]] = set()
    total_rows = 0
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            total_rows += 1
            split = row.get("split", "")
            label = row.get("label", "")
            counts[split] += 1
            labels[(split, label)] += 1
            video_groups.add((row.get("compression", ""), row.get("manipulation", ""), row.get("video_id", "")))
    for split in ("train", "val", "test"):
        print(
            f"  {split:5s} frames={counts[split]:7d} "
            f"real={labels[(split, '0')]:7d} fake={labels[(split, '1')]:7d}"
        )
    print(f"  total manifest rows:       {total_rows}")
    print(f"  unique compression/videos: {len(video_groups)}")

    basic_ok = all(counts[s] > 0 for s in ("train", "val", "test")) and all(
        labels[(s, label)] > 0 for s in ("train", "val", "test") for label in ("0", "1")
    )
    if not require_complete:
        return basic_ok

    rows_ok = total_rows == EXPECTED_FFPP_MANIFEST_ROWS
    videos_ok = len(video_groups) == EXPECTED_FFPP_MANIFEST_VIDEOS
    print(
        f"  audited rows expected:     {EXPECTED_FFPP_MANIFEST_ROWS} "
        f"({'OK' if rows_ok else 'BAD'})"
    )
    print(
        f"  audited videos expected:   {EXPECTED_FFPP_MANIFEST_VIDEOS} "
        f"({'OK' if videos_ok else 'BAD'})"
    )
    return basic_ok and rows_ok and videos_ok


def check_runtime_and_configs() -> bool:
    print("\n[5/5] Runtime and configs")
    print(f"  torch: {torch.__version__}")
    print(f"  cuda:  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  gpu:   {torch.cuda.get_device_name(0)}")
    ok = torch.cuda.is_available()
    for path in CONFIGS:
        try:
            with path.open("r", encoding="utf-8") as handle:
                cfg = yaml.safe_load(handle)
            good = cfg.get("model", {}).get("name") == "legacy_xception"
            print(f"  {'OK' if good else 'BAD':7s} {path}")
            ok &= good
        except Exception as exc:
            print(f"  BAD     {path}: {exc}")
            ok = False
    return ok


def all_subsets_complete(counts: dict[str, int]) -> bool:
    return all(counts.get(f"{compression}:{manipulation}", 0) == 1000
               for compression in ("c23", "c40")
               for manipulation in ("original", *MANIPULATIONS))


def main() -> int:
    args = parse_args()
    raw_ok, raw_counts = check_dataset(args.root)
    split_ok = check_splits()
    face_ok, face_counts = check_faces(args.faces)
    manifest_ok = check_manifest(args.manifest, require_complete=args.require_complete)
    runtime_ok = check_runtime_and_configs()

    raw_complete = all_subsets_complete(raw_counts)
    faces_complete = all_subsets_complete(face_counts)

    print("\n" + "=" * 72)
    print("Preflight summary")
    print("=" * 72)
    print(f"Raw data present:        {raw_ok}")
    print(f"Official splits valid:   {split_ok}")
    print(f"Face crops present:      {face_ok}")
    print(f"Manifest train-ready:    {manifest_ok}")
    print(f"Runtime/configs valid:   {runtime_ok}")
    print(f"All raw subsets @1000:   {raw_complete}")
    print(f"All processed @1000:     {faces_complete}")

    ready = raw_ok and split_ok and face_ok and manifest_ok and runtime_ok
    if args.require_complete:
        ready = ready and raw_complete and faces_complete
    print(f"READY:                   {ready}")
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
