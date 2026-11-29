from __future__ import annotations

import argparse
from pathlib import Path

import cv2

CATEGORIES = ("Celeb-real", "YouTube-real", "Celeb-synthesis")
EXPECTED_TOTALS = {
    "Celeb-real": 590,
    "YouTube-real": 300,
    "Celeb-synthesis": 5639,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify local Celeb-DF v2 structure and official test list.")
    parser.add_argument("--root", type=Path, default=Path("data/raw/celebdf_v2"))
    parser.add_argument("--probe-video", action="store_true")
    parser.add_argument("--require-full", action="store_true", help="Require all official category counts.")
    return parser.parse_args()


def video_dir(root: Path, category: str) -> Path:
    direct = root / category
    nested = direct / "videos"
    if nested.exists():
        return nested
    return direct


def parse_test_list(path: Path) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or parts[0] not in {"0", "1"}:
            raise ValueError(f"Invalid test-list row {lineno}: {line!r}")
        rows.append((int(parts[0]), parts[1].replace("\\", "/")))
    return rows


def main() -> int:
    args = parse_args()
    root = args.root
    print("=" * 72)
    print("Celeb-DF v2 verification")
    print("=" * 72)
    print(f"Root: {root.resolve()}")

    counts: dict[str, int] = {}
    bad = 0
    for category in CATEGORIES:
        directory = video_dir(root, category)
        videos = sorted(directory.glob("*.mp4")) if directory.exists() else []
        counts[category] = len(videos)
        print(f"{category:16s} videos={len(videos):5d} expected={EXPECTED_TOTALS[category]:5d}")
        if args.probe_video:
            for path in videos:
                cap = cv2.VideoCapture(str(path))
                ok, _ = cap.read()
                cap.release()
                if not ok:
                    bad += 1
                    print(f"  BAD: {path}")

    test_list = root / "List_of_testing_videos.txt"
    if not test_list.exists():
        print(f"MISSING test list: {test_list}")
        return 2

    rows = parse_test_list(test_list)
    missing = []
    real = 0
    fake = 0
    for official_label, rel in rows:
        path = root / Path(rel)
        if not path.exists():
            nested = root / Path(rel).parent / "videos" / Path(rel).name
            if nested.exists():
                path = nested
        if not path.exists():
            missing.append(rel)
        if official_label == 1:
            real += 1
        else:
            fake += 1

    print(f"Official test rows: {len(rows)} (real={real}, fake={fake})")
    print(f"Missing listed videos: {len(missing)}")
    print(f"Probe failures: {bad}")

    ok = len(rows) == 518 and not missing and bad == 0
    if args.require_full:
        ok = ok and all(counts[k] == EXPECTED_TOTALS[k] for k in CATEGORIES)
    print(f"READY: {ok}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
