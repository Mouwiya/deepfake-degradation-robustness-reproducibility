"""Analyze nine frozen Xception checkpoints on paired c23-reference and CRF32 crops.

Read-only inputs. Writes new CSVs in a new directory, refuses overwriting.
Bootstrap resamples VIDEO identities in label-stratified fashion, holding
checkpoints fixed; intervals are conditional on fitted checkpoints.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

REGIMES = ("standard", "compression_aware", "compression_resolution_aware")
SEEDS = (42, 123, 2026)
CONDITIONS = ("reference", "crf32")

def auc(y, s):
    return float(roc_auc_score(y, s))

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    if len(records) != 700:
        raise ValueError(f"{path} has {len(records)} rows, expected 700")
    indexed = {}
    for row in records:
        key = row["video_key"]
        if key in indexed:
            raise ValueError(f"Duplicate {key} in {path}")
        indexed[key] = row
    return indexed

def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=Path, default=Path("results/revision_2026/compression_evaluation"))
    ap.add_argument("--output-dir", type=Path, default=Path("results/revision_2026/compression_analysis"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.bootstrap < 100:
        raise ValueError("Bootstrap iterations must be >=100")
    if args.output_dir.resolve() == args.input_root.resolve():
        raise ValueError("Input and output directories must differ")
    out = args.output_dir.resolve()
    revision = (Path(__file__).resolve().parents[1] / "results/revision_2026").resolve()
    if revision not in out.parents:
        raise ValueError("Analysis outputs must be below results/revision_2026/")
    filenames = ("per_checkpoint_auc.csv", "regime_summary.csv", "paired_bootstrap.csv", "analysis_metadata.json")
    if any((out / name).exists() for name in filenames):
        raise FileExistsError(f"Refusing overwrite in {out}")
    data = {}
    canonical_keys = None
    canonical_labels = None
    canonical_manips = None
    for regime in REGIMES:
        for seed in SEEDS:
            for condition in CONDITIONS:
                path = args.input_root / regime / f"seed_{seed}" / f"{condition}_predictions.csv"
                records = read_csv(path)
                keys = tuple(sorted(records))
                labels = np.array([int(records[k]["label"]) for k in keys], dtype=np.int64)
                manips = tuple(records[k]["manipulation"] for k in keys)
                if canonical_keys is None:
                    canonical_keys, canonical_labels, canonical_manips = keys, labels, manips
                    if np.count_nonzero(labels == 0) != 140 or np.count_nonzero(labels == 1) != 560:
                        raise ValueError("Expected 140 real and 560 fake video identities")
                elif keys != canonical_keys or not np.array_equal(labels, canonical_labels) or manips != canonical_manips:
                    raise ValueError(f"Video identities/labels differ in {path}")
                scores = np.array([float(records[k]["score"]) for k in keys], dtype=np.float64)
                if not np.isfinite(scores).all():
                    raise ValueError(f"Non-finite probabilities in {path}")
                data[(regime, seed, condition)] = scores

    rows = []
    summary = []
    y = canonical_labels
    for regime in REGIMES:
        ref_aucs, crf_aucs, changes = [], [], []
        for seed in SEEDS:
            ref = auc(y, data[(regime, seed, "reference")])
            crf = auc(y, data[(regime, seed, "crf32")])
            rows.append(dict(regime=regime, seed=seed, reference_auc=ref, crf32_auc=crf,
                             crf32_minus_reference=crf-ref))
            ref_aucs.append(ref); crf_aucs.append(crf); changes.append(crf-ref)
        summary.append(dict(regime=regime, n_seeds=3,
                            reference_auc_mean=np.mean(ref_aucs), reference_auc_sd=np.std(ref_aucs, ddof=1),
                            crf32_auc_mean=np.mean(crf_aucs), crf32_auc_sd=np.std(crf_aucs, ddof=1),
                            change_mean=np.mean(changes), change_sd=np.std(changes, ddof=1)))
    # Pairing is by video identity; stratify real versus fake. Same resamples
    # apply to all checkpoints and conditions, enabling paired differences.
    rng = np.random.default_rng(args.seed)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = defaultdict(list)
    comparisons = ("compression_aware", "compression_resolution_aware")
    for _ in range(args.bootstrap):
        ids = np.concatenate((rng.choice(negatives, len(negatives), replace=True),
                              rng.choice(positives, len(positives), replace=True)))
        ys = y[ids]
        vals = {}
        for regime in REGIMES:
            vals[regime] = {}
            for condition in CONDITIONS:
                vals[regime][condition] = np.mean([
                    auc(ys, data[(regime, seed, condition)][ids]) for seed in SEEDS])
            vals[regime]["change"] = vals[regime]["crf32"] - vals[regime]["reference"]
        for regime in comparisons:
            for metric in ("reference", "crf32", "change"):
                diffs[(regime, metric)].append(vals[regime][metric] - vals["standard"][metric])
    bootstrap = []
    estimates = {s["regime"]: s for s in summary}
    for regime in comparisons:
        for metric, field in (("reference", "reference_auc_mean"),
                              ("crf32", "crf32_auc_mean"), ("change", "change_mean")):
            point = float(estimates[regime][field]) - float(estimates["standard"][field])
            lo, hi = np.quantile(diffs[(regime, metric)], [0.025, 0.975])
            bootstrap.append(dict(comparison=f"{regime} minus standard",
                                  measure=metric, difference=point, ci_lower=lo, ci_upper=hi,
                                  bootstrap_replicates=args.bootstrap))
    # Per-manipulation descriptive paired subset AUC (140 genuine vs 140 fakes).
    subset_rows = []
    for manipulation in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"):
        ids = np.array([i for i, m in enumerate(canonical_manips) if m in ("original", manipulation)])
        if len(ids) != 280:
            raise ValueError(f"{manipulation} has {len(ids)} expected 280 paired videos")
        for regime in REGIMES:
            for condition in CONDITIONS:
                vals = [auc(y[ids], data[(regime, seed, condition)][ids]) for seed in SEEDS]
                subset_rows.append(dict(manipulation=manipulation, regime=regime, condition=condition,
                                        auc_mean=np.mean(vals), auc_sd=np.std(vals, ddof=1)))
    filenames = list(filenames) + ["per_manipulation_auc.csv"]
    if any((out / name).exists() for name in filenames):
        raise FileExistsError(f"Refusing overwrite in {out}")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_checkpoint_auc.csv", list(rows[0]), rows)
    write_csv(out / "regime_summary.csv", list(summary[0]), summary)
    write_csv(out / "paired_bootstrap.csv", list(bootstrap[0]), bootstrap)
    write_csv(out / "per_manipulation_auc.csv", list(subset_rows[0]), subset_rows)
    with (out / "analysis_metadata.json").open("x", encoding="utf-8") as f:
        json.dump(dict(seed=args.seed, bootstrap_replicates=args.bootstrap,
                       identities=700, seeds=SEEDS, regimes=REGIMES,
                       caveat="Stratified video bootstrap conditional on 3 fixed checkpoints; does not quantify training-seed uncertainty or adjust for multiple tests."), f, indent=2)
    for row in summary:
        print(f"{row['regime']}: reference {row['reference_auc_mean']:.6f} +/- {row['reference_auc_sd']:.6f}; "
              f"CRF32 {row['crf32_auc_mean']:.6f} +/- {row['crf32_auc_sd']:.6f}; "
              f"change {row['change_mean']:+.6f}")
    for row in bootstrap:
        print(f"{row['comparison']} [{row['measure']}]: {row['difference']:+.6f} "
              f"95% CI [{row['ci_lower']:+.6f}, {row['ci_upper']:+.6f}]")
    print(f"Written (without overwrite): {out}")

if __name__ == "__main__":
    main()
