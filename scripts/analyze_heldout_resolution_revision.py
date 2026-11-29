"""Aggregate held-out resolution experiment and paired video-level bootstrap.

Run after all nine evaluations:
  python scripts/analyze_heldout_resolution_revision.py

Reads existing per-video predictions only. Writes new revision-only CSV files and
refuses to overwrite them. Bootstrap uncertainty is CONDITIONAL on the 3 frozen
trained checkpoints; it does not measure retraining variability.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
REGIMES = ("standard", "compression_aware", "compression_resolution_aware")
SEEDS = (42, 123, 2026)
CONDITIONS = (("c23", 192), ("c23", 136), ("c40", 192), ("c40", 136))


def write_csv(path, rows, fields):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed")
    args = p.parse_args()
    if args.bootstrap < 100:
        raise ValueError("bootstrap resamples must be >= 100")
    input_dir = ROOT / "results" / "revision_2026" / "heldout_resolution"
    output_dir = input_dir / "analysis"
    summary_path = output_dir / "heldout_auc_summary.csv"
    delta_path = output_dir / "heldout_auc_paired_bootstrap.csv"
    if summary_path.exists() or delta_path.exists():
        raise FileExistsError("Analysis outputs exist; preserve prior results instead of overwriting.")

    # Condition -> regime -> seed -> video_key -> (label, score)
    data = defaultdict(lambda: defaultdict(dict))
    for regime in REGIMES:
        for seed in SEEDS:
            path = input_dir / f"{regime}_seed{seed}_predictions.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            with path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    condition = (row["compression"], int(row["resolution"]))
                    if condition not in CONDITIONS:
                        raise ValueError(f"Unexpected test condition in {path}: {condition}")
                    if int(row["seed"]) != seed or row["experiment"] != regime:
                        raise ValueError(f"Run identity mismatch in {path}")
                    key = row["video_key"]
                    if key in data[condition][regime].get(seed, {}):
                        raise ValueError(f"Duplicate video_key: {key}")
                    data[condition][regime].setdefault(seed, {})[key] = (int(row["label"]), float(row["score"]))

    summaries, deltas = [], []
    for compression, resolution in CONDITIONS:
        condition = (compression, resolution)
        reference = data[condition]["standard"][SEEDS[0]]
        keys = sorted(reference)
        if len(keys) != 700:
            raise ValueError(f"Expected 700 test videos at {condition}, found {len(keys)}")
        labels = np.array([reference[k][0] for k in keys], dtype=int)
        scores = {}
        for regime in REGIMES:
            all_scores = []
            for seed in SEEDS:
                records = data[condition][regime][seed]
                if set(records) != set(keys):
                    raise ValueError(f"Video key mismatch for {condition}: {regime}, {seed}")
                this_labels = np.array([records[k][0] for k in keys], dtype=int)
                if not np.array_equal(labels, this_labels):
                    raise ValueError(f"Label mismatch for {condition}: {regime}, {seed}")
                all_scores.append([records[k][1] for k in keys])
            scores[regime] = np.array(all_scores, dtype=float)
            aucs = np.array([roc_auc_score(labels, v) for v in scores[regime]])
            summaries.append(dict(compression=compression, resolution=resolution,
                                  regime=regime, videos=len(keys),
                                  auc_mean=float(aucs.mean()), auc_sd=float(aucs.std(ddof=1)),
                                  seed_42=float(aucs[0]), seed_123=float(aucs[1]),
                                  seed_2026=float(aucs[2])))
        # Draw identical stratified video indices for ALL models/seeds.
        rng = np.random.default_rng(args.seed)
        negatives = np.flatnonzero(labels == 0)
        positives = np.flatnonzero(labels == 1)
        if len(negatives) == 0 or len(positives) == 0:
            raise ValueError("Need both classes for ROC-AUC")
        differences = {regime: [] for regime in REGIMES if regime != "standard"}
        for _ in range(args.bootstrap):
            indices = np.concatenate((rng.choice(negatives, len(negatives), replace=True),
                                      rng.choice(positives, len(positives), replace=True)))
            ref_auc = np.mean([roc_auc_score(labels[indices], s[indices])
                               for s in scores["standard"]])
            for regime in differences:
                candidate = np.mean([roc_auc_score(labels[indices], s[indices])
                                     for s in scores[regime]])
                differences[regime].append(candidate - ref_auc)
        for regime, sampled in differences.items():
            point = np.mean([roc_auc_score(labels, v) for v in scores[regime]]) - np.mean(
                [roc_auc_score(labels, v) for v in scores["standard"]])
            low, high = np.quantile(sampled, [0.025, 0.975])
            deltas.append(dict(compression=compression, resolution=resolution,
                               comparison=f"{regime}_vs_standard",
                               delta_auc=float(point), ci_95_low=float(low),
                               ci_95_high=float(high), resamples=args.bootstrap,
                               bootstrap_seed=args.seed, uncertainty="test_video_conditional_on_3_checkpoints"))
    write_csv(summary_path, summaries,
              ("compression", "resolution", "regime", "videos", "auc_mean", "auc_sd",
               "seed_42", "seed_123", "seed_2026"))
    write_csv(delta_path, deltas,
              ("compression", "resolution", "comparison", "delta_auc", "ci_95_low",
               "ci_95_high", "resamples", "bootstrap_seed", "uncertainty"))
    for row in summaries:
        print(f"{row['compression']}@{row['resolution']} {row['regime']}: "
              f"AUC={row['auc_mean']:.5f} +/- {row['auc_sd']:.5f}")
    for row in deltas:
        print(f"{row['compression']}@{row['resolution']} {row['comparison']}: "
              f"delta={row['delta_auc']:+.5f}, 95% CI [{row['ci_95_low']:+.5f}, {row['ci_95_high']:+.5f}]")
    print(f"Saved: {summary_path}")
    print(f"Saved: {delta_path}")


if __name__ == "__main__":
    main()
