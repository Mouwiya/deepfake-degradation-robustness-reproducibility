from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits"
EXPECTED_COUNTS = {"train": 360, "val": 70, "test": 70}  # source pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and validate official FaceForensics++ splits.")
    parser.add_argument("--output", type=Path, default=Path("data/splits/ffpp_official"))
    return parser.parse_args()


def validate_split(name: str, payload: object) -> None:
    if not isinstance(payload, list):
        raise ValueError(f"{name}: expected list, got {type(payload).__name__}")
    expected = EXPECTED_COUNTS[name]
    if len(payload) != expected:
        raise ValueError(f"{name}: expected {expected} source pairs, got {len(payload)}")
    ids: list[str] = []
    for pair in payload:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"{name}: malformed pair {pair!r}")
        for item in pair:
            value = str(item)
            if len(value) != 3 or not value.isdigit():
                raise ValueError(f"{name}: invalid source id {item!r}")
            ids.append(value)
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate source IDs detected")


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    split_ids: dict[str, set[str]] = {}
    for name in ("train", "val", "test"):
        url = f"{BASE_URL}/{name}.json"
        destination = args.output / f"{name}.json"
        print(f"Downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read()
        payload = json.loads(raw.decode("utf-8"))
        validate_split(name, payload)
        destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        ids = {str(item) for pair in payload for item in pair}
        split_ids[name] = ids
        print(f"  {name}: {len(payload)} pairs / {len(ids)} source videos -> {destination}")

    names = list(split_ids)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = split_ids[left] & split_ids[right]
            if overlap:
                raise ValueError(f"Split leakage between {left} and {right}: {sorted(overlap)[:10]}")

    total = sum(len(ids) for ids in split_ids.values())
    if total != 1000:
        raise ValueError(f"Expected 1000 unique source videos, got {total}")

    print("Official FF++ splits validated: train=720, val=140, test=140 source videos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
