from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
EXPERIMENTS = [
    ("standard", Path("configs/standard.yaml")),
    ("compression_aware", Path("configs/compression_aware.yaml")),
    ("compression_resolution_aware", Path("configs/compression_resolution_aware.yaml")),
]
MANIPULATIONS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete FF++ degradation-robustness experiment end to end."
    )
    parser.add_argument("--root", type=Path, default=Path("data/raw/faceforensics"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--skip-preprocessing", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--force", action="store_true", help="Retrain/re-evaluate even if outputs exist.")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--with-celebdf", action="store_true", help="Run test-only Celeb-DF v2 external validation.")
    parser.add_argument("--celebdf-root", type=Path, default=Path("data/raw/celebdf_v2"))
    return parser.parse_args()


def raw_subset_counts(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for compression in ("c23", "c40"):
        original = root / "original_sequences" / "youtube" / compression / "videos"
        counts[f"{compression}:original"] = len(list(original.glob("*.mp4"))) if original.exists() else 0
        for manipulation in MANIPULATIONS:
            directory = root / "manipulated_sequences" / manipulation / compression / "videos"
            counts[f"{compression}:{manipulation}"] = len(list(directory.glob("*.mp4"))) if directory.exists() else 0
    return counts


def require_complete_raw(root: Path) -> dict[str, int]:
    counts = raw_subset_counts(root)
    incomplete = {key: value for key, value in counts.items() if value != 1000}
    if incomplete:
        lines = ["Raw FF++ acquisition is not complete; refusing to launch final pipeline."]
        for key in sorted(counts):
            lines.append(f"  {key:24s} {counts[key]:4d}/1000")
        raise SystemExit("\n".join(lines))
    return counts


def append_log(log_path: Path, event: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def run_command(command: list[str], log_path: Path) -> None:
    printable = subprocess.list2cmdline(command)
    print("\n" + "=" * 80)
    print(printable)
    print("=" * 80)
    started = time.time()
    append_log(
        log_path,
        {"event": "start", "time_utc": datetime.now(timezone.utc).isoformat(), "command": command},
    )
    try:
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        append_log(
            log_path,
            {
                "event": "failure",
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "command": command,
                "returncode": exc.returncode,
                "elapsed_seconds": time.time() - started,
            },
        )
        raise
    append_log(
        log_path,
        {
            "event": "success",
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "command": command,
            "elapsed_seconds": time.time() - started,
        },
    )


def ensure_official_splits(log_path: Path) -> None:
    split_dir = REPO_ROOT / "data" / "splits" / "ffpp_official"
    required = [split_dir / f"{split}.json" for split in ("train", "val", "test")]
    if all(path.exists() for path in required):
        print("Official FF++ split files already present; skipping download.")
        return
    run_command([PYTHON, "scripts/download_ffpp_splits.py"], log_path)


def preprocess_ffpp(root: Path, num_frames: int, log_path: Path) -> None:
    for compression in ("c23", "c40"):
        run_command(
            [
                PYTHON,
                "scripts/preprocess_ffpp.py",
                "--root",
                str(root),
                "--compression",
                compression,
                "--num-frames",
                str(num_frames),
            ],
            log_path,
        )


def checkpoint_path(experiment: str, seed: int) -> Path:
    return REPO_ROOT / "results" / "raw" / experiment / f"seed_{seed}" / "best.pt"


def metrics_path(experiment: str, seed: int) -> Path:
    return REPO_ROOT / "results" / "summaries" / experiment / f"seed_{seed}_ffpp_metrics.csv"


def celebdf_metrics_path(experiment: str, seed: int) -> Path:
    return REPO_ROOT / "results" / "summaries" / experiment / f"seed_{seed}_celebdf_metrics.csv"


def train_all(seeds: list[int], force: bool, log_path: Path) -> None:
    for experiment, config in EXPERIMENTS:
        for seed in seeds:
            checkpoint = checkpoint_path(experiment, seed)
            if checkpoint.exists() and not force:
                print(f"SKIP training: {checkpoint} already exists")
                continue
            run_command(
                [PYTHON, "scripts/train_xception.py", "--config", str(config), "--seed", str(seed)],
                log_path,
            )


def evaluate_all(seeds: list[int], force: bool, log_path: Path) -> None:
    for experiment, config in EXPERIMENTS:
        for seed in seeds:
            checkpoint = checkpoint_path(experiment, seed)
            if not checkpoint.exists():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
            output = metrics_path(experiment, seed)
            if output.exists() and not force:
                print(f"SKIP evaluation: {output} already exists")
                continue
            run_command(
                [
                    PYTHON,
                    "scripts/evaluate_xception.py",
                    "--config",
                    str(config),
                    "--checkpoint",
                    str(checkpoint),
                    "--seed",
                    str(seed),
                ],
                log_path,
            )


def prepare_celebdf(root: Path, num_frames: int, force: bool, log_path: Path) -> None:
    test_list = root / "List_of_testing_videos.txt"
    if not test_list.exists():
        raise SystemExit(
            "Celeb-DF v2 external validation was requested, but the authorized dataset is not present.\n"
            f"Expected: {test_list}\n"
            "See docs/celebdf_v2.md for the official access procedure and expected layout."
        )

    run_command(
        [PYTHON, "scripts/verify_celebdf.py", "--root", str(root), "--probe-video", "--require-full"],
        log_path,
    )

    # Always run the resumable preprocessor and rebuild the manifest. This avoids
    # treating a stale/partial manifest from a smoke test as a complete dataset.
    run_command(
        [
            PYTHON,
            "scripts/preprocess_celebdf.py",
            "--root",
            str(root),
            "--num-frames",
            str(num_frames),
        ],
        log_path,
    )
    run_command([PYTHON, "scripts/build_celebdf_manifest.py", "--root", str(root)], log_path)


def evaluate_celebdf_all(seeds: list[int], force: bool, log_path: Path) -> None:
    for experiment, config in EXPERIMENTS:
        for seed in seeds:
            checkpoint = checkpoint_path(experiment, seed)
            if not checkpoint.exists():
                raise FileNotFoundError(f"Missing FF++ checkpoint for external evaluation: {checkpoint}")
            output = celebdf_metrics_path(experiment, seed)
            if output.exists() and not force:
                print(f"SKIP Celeb-DF evaluation: {output} already exists")
                continue
            run_command(
                [
                    PYTHON,
                    "scripts/evaluate_celebdf.py",
                    "--config",
                    str(config),
                    "--checkpoint",
                    str(checkpoint),
                    "--seed",
                    str(seed),
                    "--output",
                    str(output),
                ],
                log_path,
            )


def generate_outputs(seeds: list[int], log_path: Path, with_celebdf: bool) -> None:
    run_command(
        [PYTHON, "scripts/generate_outputs.py", "--seeds", *[str(seed) for seed in seeds]],
        log_path,
    )
    if with_celebdf:
        run_command(
            [PYTHON, "scripts/generate_celebdf_outputs.py", "--seeds", *[str(seed) for seed in seeds]],
            log_path,
        )


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = REPO_ROOT / "results" / "logs" / f"run_experiment_{timestamp}.jsonl"

    print("Deepfake robustness end-to-end experiment")
    print(f"Python:          {PYTHON}")
    print(f"Seeds:           {args.seeds}")
    print(f"Celeb-DF v2:     {args.with_celebdf}")
    print(f"Log:             {log_path}")

    counts = require_complete_raw(args.root)
    append_log(log_path, {"event": "raw_counts", "counts": counts})

    ensure_official_splits(log_path)
    run_command([PYTHON, "scripts/verify_ffpp.py", "--root", str(args.root), "--probe-video"], log_path)

    if not args.skip_preprocessing:
        preprocess_ffpp(args.root, args.num_frames, log_path)
    else:
        print("Skipping FF++ preprocessing by request.")

    run_command([PYTHON, "scripts/build_ffpp_manifest.py"], log_path)
    run_command([PYTHON, "scripts/preflight_experiment.py", "--root", str(args.root), "--require-complete"], log_path)

    if not args.skip_training:
        train_all(args.seeds, args.force, log_path)
    else:
        print("Skipping training by request.")

    if not args.skip_evaluation:
        evaluate_all(args.seeds, args.force, log_path)
    else:
        print("Skipping FF++ evaluation by request.")

    if args.with_celebdf:
        prepare_celebdf(args.celebdf_root, args.num_frames, args.force, log_path)
        if not args.skip_evaluation:
            evaluate_celebdf_all(args.seeds, args.force, log_path)
        else:
            print("Skipping Celeb-DF evaluation by request.")

    generate_outputs(args.seeds, log_path, args.with_celebdf and not args.skip_evaluation)

    append_log(
        log_path,
        {
            "event": "pipeline_complete",
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": args.seeds,
            "with_celebdf": args.with_celebdf,
        },
    )
    print("\nAll requested stages completed successfully.")
    print("Paper-ready tables:  results/tables and paper/tables")
    print("Paper-ready figures: results/figures and paper/figures")
    if args.with_celebdf:
        print("External table:       table5_celebdf_external_validation")
    print(f"Pipeline log:         {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
