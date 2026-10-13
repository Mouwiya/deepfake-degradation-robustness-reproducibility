from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EXPERIMENTS = ["standard", "compression_aware", "compression_resolution_aware"]
LABELS = {
    "standard": "Standard",
    "compression_aware": "Compression-aware",
    "compression_resolution_aware": "Compression+resolution-aware",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired stratified video bootstrap CIs for FF++ ROC-AUC and AUC deltas."
    )
    parser.add_argument("--summaries", type=Path, default=Path("results/summaries"))
    parser.add_argument("--output", type=Path, default=Path("results/tables/table_bootstrap_ffpp.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def load_predictions(root: Path, seeds: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for experiment in EXPERIMENTS:
        for seed in seeds:
            path = root / experiment / f"seed_{seed}_ffpp_predictions.csv"
            if not path.exists():
                missing.append(str(path))
                continue
            frame = pd.read_csv(path)
            frame["seed"] = int(seed)
            frame["experiment"] = experiment
            frames.append(frame)
    if missing:
        raise FileNotFoundError("Missing prediction files:\n  " + "\n  ".join(missing))
    return pd.concat(frames, ignore_index=True)


def condition_matrix(frame: pd.DataFrame, seeds: list[int]) -> tuple[np.ndarray, dict[tuple[str, int], np.ndarray], list[str]]:
    key_sets = []
    for experiment in EXPERIMENTS:
        for seed in seeds:
            part = frame[(frame["experiment"] == experiment) & (frame["seed"] == seed)]
            key_sets.append(set(part["video_key"].astype(str)))
    common = sorted(set.intersection(*key_sets))
    if not common:
        raise ValueError("No common video keys across experiments/seeds.")

    labels: np.ndarray | None = None
    scores: dict[tuple[str, int], np.ndarray] = {}
    for experiment in EXPERIMENTS:
        for seed in seeds:
            part = frame[(frame["experiment"] == experiment) & (frame["seed"] == seed)].copy()
            part["video_key"] = part["video_key"].astype(str)
            part = part.set_index("video_key").loc[common]
            y = part["label"].to_numpy(dtype=np.int64)
            if labels is None:
                labels = y
            elif not np.array_equal(labels, y):
                raise ValueError("Label mismatch across paired prediction files.")
            scores[(experiment, seed)] = part["score"].to_numpy(dtype=np.float64)
    assert labels is not None
    return labels, scores, common


def stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    real = np.flatnonzero(y == 0)
    fake = np.flatnonzero(y == 1)
    if len(real) == 0 or len(fake) == 0:
        raise ValueError("Bootstrap requires both classes.")
    real_sample = rng.choice(real, size=len(real), replace=True)
    fake_sample = rng.choice(fake, size=len(fake), replace=True)
    return np.concatenate([real_sample, fake_sample])


def ci(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def main() -> int:
    args = parse_args()
    predictions = load_predictions(args.summaries, args.seeds)
    rng = np.random.default_rng(args.bootstrap_seed)
    records: list[dict[str, object]] = []

    conditions = sorted(
        predictions[["compression", "resolution"]].drop_duplicates().itertuples(index=False, name=None),
        key=lambda x: (str(x[0]), -int(x[1])),
    )

    for compression, resolution in conditions:
        frame = predictions[
            (predictions["compression"] == compression)
            & (predictions["resolution"] == resolution)
        ].copy()
        y, scores, common = condition_matrix(frame, args.seeds)

        point_auc: dict[str, float] = {}
        for experiment in EXPERIMENTS:
            aucs = [roc_auc_score(y, scores[(experiment, seed)]) for seed in args.seeds]
            point_auc[experiment] = float(np.mean(aucs))

        boot_auc = {experiment: np.empty(args.iterations, dtype=np.float64) for experiment in EXPERIMENTS}
        for i in range(args.iterations):
            idx = stratified_indices(y, rng)
            yb = y[idx]
            for experiment in EXPERIMENTS:
                seed_aucs = [
                    roc_auc_score(yb, scores[(experiment, seed)][idx])
                    for seed in args.seeds
                ]
                boot_auc[experiment][i] = float(np.mean(seed_aucs))

        for experiment in EXPERIMENTS:
            low, high = ci(boot_auc[experiment])
            records.append({
                "compression": compression,
                "resolution": int(resolution),
                "comparison": LABELS[experiment],
                "estimate": point_auc[experiment],
                "ci95_low": low,
                "ci95_high": high,
                "delta_vs_standard": point_auc[experiment] - point_auc["standard"],
                "delta_ci95_low": np.nan,
                "delta_ci95_high": np.nan,
                "videos": len(common),
                "seeds": ",".join(str(s) for s in args.seeds),
                "bootstrap_iterations": args.iterations,
            })

        for experiment in EXPERIMENTS[1:]:
            delta = boot_auc[experiment] - boot_auc["standard"]
            low, high = ci(delta)
            for row in reversed(records):
                if (
                    row["compression"] == compression
                    and row["resolution"] == int(resolution)
                    and row["comparison"] == LABELS[experiment]
                ):
                    row["delta_ci95_low"] = low
                    row["delta_ci95_high"] = high
                    break

    output = pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)

    print("Paired stratified video bootstrap complete")
    print(f"Seeds:       {args.seeds}")
    print(f"Iterations:  {args.iterations}")
    print(f"Output:      {args.output}")
    print()
    focus = output[output["comparison"] != "Standard"]
    for _, row in focus.iterrows():
        print(
            f"{row['compression']}@{int(row['resolution'])} | {row['comparison']:28s} "
            f"AUC={row['estimate']:.4f} "
            f"delta={row['delta_vs_standard']:+.4f} "
            f"delta95%=[{row['delta_ci95_low']:+.4f}, {row['delta_ci95_high']:+.4f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
