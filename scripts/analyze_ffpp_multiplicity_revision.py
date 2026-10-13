"""Bonferroni percentile bootstrap intervals for 12 original FF++ contrasts.

The script reads original per-video predictions, resamples original video
identities paired across all conditions and regimes, and writes only new files.
Intervals are conditional on nine fixed trained checkpoints. Post-review,
exploratory family-wise sensitivity analysis, not preregistered inference.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

REGIMES = ("standard", "compression_aware", "compression_resolution_aware")
SEEDS = (42, 123, 2026)
CONDITIONS = tuple((c, r) for c in ("c23", "c40") for r in (224, 160, 112))
COMPARISONS = REGIMES[1:]
N_TESTS = len(CONDITIONS) * len(COMPARISONS)

def write(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("results/summaries"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/revision_2026/ffpp_multiplicity_v1"))
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 2000:
        raise ValueError("At least 2,000 resamples required; 10,000 recommended")
    output = args.output_dir.resolve()
    revision_root = (Path(__file__).resolve().parents[1] / "results/revision_2026").resolve()
    if revision_root not in output.parents:
        raise ValueError("Output directory must be under results/revision_2026")
    files = ["adjusted_intervals.csv", "analysis_metadata.json"]
    if any((output / f).exists() for f in files):
        raise FileExistsError(f"Refusing to overwrite existing results in {output}")
    source = {}
    identity = None
    for regime in REGIMES:
        for seed in SEEDS:
            path = args.input_root / regime / f"seed_{seed}_ffpp_predictions.csv"
            with path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            grouped = {condition: {} for condition in CONDITIONS}
            for row in rows:
                cond = (row["compression"], int(row["resolution"]))
                if cond not in grouped:
                    continue
                key = row["video_key"]
                if key in grouped[cond]:
                    raise ValueError(f"Duplicate video key: {path}, {cond}, {key}")
                grouped[cond][key] = row
            scores = {}
            for cond in CONDITIONS:
                items = grouped[cond]
                if len(items) != 700:
                    raise ValueError(f"Expected 700 videos: {path}, {cond}, found {len(items)}")
                keys = tuple(sorted(items))
                labels = tuple(int(items[k]["label"]) for k in keys)
                manips = tuple(items[k]["manipulation"] for k in keys)
                if identity is None:
                    identity = (keys, labels, manips)
                elif identity != (keys, labels, manips):
                    raise ValueError(f"Unmatched video identities / labels: {path}, {cond}")
                s = np.array([float(items[k]["score"]) for k in keys], dtype=np.float64)
                if not np.isfinite(s).all():
                    raise ValueError(f"Invalid score in {path}, {cond}")
                scores[cond] = s
            source[regime, seed] = scores
    y = np.asarray(identity[1], dtype=np.int64)
    negatives = np.flatnonzero(y == 0)
    positives = np.flatnonzero(y == 1)
    if len(negatives) != 140 or len(positives) != 560:
        raise ValueError(f"Expected 140 genuine + 560 fake videos, found {len(negatives)} + {len(positives)}")
    contrasts = [(cond, comp) for cond in CONDITIONS for comp in COMPARISONS]
    point = {}
    for cond, comp in contrasts:
        point[cond, comp] = np.mean([
            roc_auc_score(y, source[comp, seed][cond]) -
            roc_auc_score(y, source["standard", seed][cond])
            for seed in SEEDS
        ])
    estimates = {item: np.empty(args.bootstrap) for item in contrasts}
    rng = np.random.default_rng(args.seed)
    for b in range(args.bootstrap):
        idx = np.concatenate([rng.choice(negatives, len(negatives), replace=True),
                              rng.choice(positives, len(positives), replace=True)])
        yy = y[idx]
        for cond in CONDITIONS:
            means = {
                regime: np.mean([roc_auc_score(yy, source[regime, seed][cond][idx]) for seed in SEEDS])
                for regime in REGIMES
            }
            for comp in COMPARISONS:
                estimates[cond, comp][b] = means[comp] - means["standard"]
        if (b + 1) % 2000 == 0:
            print(f"Bootstrap draws complete: {b+1}/{args.bootstrap}", flush=True)
    alpha = 0.05
    q_adjusted = (alpha / (2 * N_TESTS), 1 - alpha / (2 * N_TESTS))
    results = []
    for cond, comp in contrasts:
        v = estimates[cond, comp]
        lo, hi = np.quantile(v, [0.025, 0.975])
        alo, ahi = np.quantile(v, q_adjusted)
        results.append(dict(compression=cond[0], effective_resolution=cond[1],
                            comparison=f"{comp} minus standard",
                            auc_difference=float(point[cond,comp]),
                            ci95_low=float(lo), ci95_high=float(hi),
                            bonferroni_low=float(alo), bonferroni_high=float(ahi),
                            adjusted_interval_excludes_zero=bool(alo > 0 or ahi < 0),
                            bootstrap_replicates=args.bootstrap))
    output.mkdir(parents=True, exist_ok=True)
    write(output / "adjusted_intervals.csv", results)
    with (output / "analysis_metadata.json").open("x", encoding="utf-8") as f:
        json.dump(dict(seed=args.seed, resamples=args.bootstrap, alpha=alpha,
                       comparison_family_size=N_TESTS, adjusted_quantiles=q_adjusted,
                       input_root=str(args.input_root), seeds=SEEDS,
                       methodology="Paired video-label-stratified percentile bootstrap; conditional on nine frozen models",
                       limitations="Post-review exploratory multiplicity sensitivity; Bonferroni percentile intervals have approximate coverage and do not quantify retraining uncertainty"),
                  f, indent=2)
    for row in results:
        print(f"{row['compression']}@{row['effective_resolution']} {row['comparison']}: "
              f"Δ={row['auc_difference']:+.5f} "
              f"Bonferroni CI [{row['bonferroni_low']:+.5f}, {row['bonferroni_high']:+.5f}] "
              f"excludes_zero={row['adjusted_interval_excludes_zero']}")
    print(f"Results saved to: {output}")

if __name__ == "__main__":
    main()
