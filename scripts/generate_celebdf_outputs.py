from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENTS = ["standard", "compression_aware", "compression_resolution_aware"]
LABELS = {
    "standard": "Standard",
    "compression_aware": "Compression-aware",
    "compression_resolution_aware": "Compression+resolution-aware",
}
METRICS = ["roc_auc", "average_precision", "accuracy", "f1", "precision", "recall", "eer"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Celeb-DF v2 external-validation table.")
    parser.add_argument("--summaries", type=Path, default=Path("results/summaries"))
    parser.add_argument("--tables", type=Path, default=Path("results/tables"))
    parser.add_argument("--paper-tables", type=Path, default=Path("paper/tables"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    return parser.parse_args()


def fmt(mean: float, std: float) -> str:
    return f"{mean:.4f}" if np.isnan(std) else f"{mean:.4f} ± {std:.4f}"


def main() -> int:
    args = parse_args()
    frames = []
    missing = []
    for experiment in EXPERIMENTS:
        for seed in args.seeds:
            path = args.summaries / experiment / f"seed_{seed}_celebdf_metrics.csv"
            if not path.exists():
                missing.append(str(path))
            else:
                frames.append(pd.read_csv(path))
    if missing:
        raise FileNotFoundError("Missing Celeb-DF evaluation files:\n  " + "\n  ".join(missing))

    metrics = pd.concat(frames, ignore_index=True)
    records = []
    for (experiment, resolution), group in metrics.groupby(["experiment", "resolution"]):
        row = {
            "experiment": LABELS.get(experiment, experiment),
            "resolution": int(resolution),
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in METRICS:
            row[metric] = fmt(float(group[metric].mean()), float(group[metric].std(ddof=1)))
        records.append(row)
    table = pd.DataFrame(records).sort_values(["experiment", "resolution"])

    args.tables.mkdir(parents=True, exist_ok=True)
    args.paper_tables.mkdir(parents=True, exist_ok=True)
    csv_path = args.tables / "table5_celebdf_external_validation.csv"
    tex_path = args.tables / "table5_celebdf_external_validation.tex"
    table.to_csv(csv_path, index=False)
    latex = table.to_latex(index=False, escape=True)
    tex_path.write_text(latex, encoding="utf-8")
    (args.paper_tables / tex_path.name).write_text(latex, encoding="utf-8")
    print(f"Celeb-DF table: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
