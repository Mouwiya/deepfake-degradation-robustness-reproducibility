"""Generate reviewer diagnostic figures and an editable Word supplementary table.

Version 2: class-normalized bin mass for legibility and support-sized reliability markers.

Uses private original prediction CSVs and aggregate metrics; never modifies V6,
original predictions, or the frozen reproducibility repository.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

REGIMES = ("standard", "compression_aware", "compression_resolution_aware")
NAMES = {
    "standard": "Standard",
    "compression_aware": "Compression-aware",
    "compression_resolution_aware": "Compression+resolution-aware",
}
COLORS = {"standard": "C0", "compression_aware": "C1", "compression_resolution_aware": "C2"}
SEEDS = (42, 123, 2026)


def load(root: Path, dataset: str, regime: str, seed: int) -> pd.DataFrame:
    filename = root / regime / f"seed_{seed}_{dataset}_predictions.csv"
    frame = pd.read_csv(filename)
    necessary = {"resolution", "label", "score", "seed", "video_key"}
    if dataset == "ffpp":
        necessary.add("compression")
    if not necessary.issubset(frame.columns):
        raise ValueError(f"Missing columns in {filename}")
    if frame[list(necessary)].isna().any().any():
        raise ValueError(f"Missing values in {filename}")
    if frame["seed"].nunique() != 1 or int(frame["seed"].iloc[0]) != seed:
        raise ValueError(f"Incorrect seed in {filename}")
    if not frame["score"].between(0, 1).all() or not frame["label"].isin((0, 1)).all():
        raise ValueError(f"Invalid scores or labels in {filename}")
    return frame


def save(fig, folder: Path, name: str) -> None:
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def distribution_figure(root: Path, out: Path) -> None:
    # Four panels, matching the existing white background, Matplotlib C0/C1/C2 colors.
    conditions = (("c23", 224), ("c23", 112), ("c40", 224), ("c40", 112))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True, sharey=True)
    edges = np.linspace(0, 1, 26)
    for ax, (compression, resolution) in zip(axes.flat, conditions):
        for regime in ("standard", "compression_resolution_aware"):
            frames = []
            for seed in SEEDS:
                frame = load(root, "ffpp", regime, seed)
                frames.append(frame[(frame.compression == compression) & (frame.resolution == resolution)])
            # Each curve averages normalized histograms across seeds, rather than treating
            # repeated video identities from multiple checkpoints as independent samples.
            for label, linestyle in ((0, "-"), (1, "--")):
                densities = [
                    np.histogram(part.loc[part.label == label, "score"], bins=edges, density=False)[0] / max(1, int((part.label == label).sum()))
                    for part in frames
                ]
                ax.step((edges[:-1] + edges[1:]) / 2, np.mean(densities, axis=0),
                        where="mid", color=COLORS[regime], linestyle=linestyle,
                        linewidth=1.8)
        ax.set_title(f"{compression}@{resolution}")
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.25)
    for ax in axes[-1, :]:
        ax.set_xlabel("Predicted fake probability")
    for ax in axes[:, 0]:
        ax.set_ylabel("Fraction of class videos / bin")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=COLORS["standard"], lw=2, label="Standard"),
        Line2D([0], [0], color=COLORS["compression_resolution_aware"], lw=2,
               label="Compression+resolution-aware"),
        Line2D([0], [0], color="black", lw=2, linestyle="-", label="Real"),
        Line2D([0], [0], color="black", lw=2, linestyle="--", label="Fake"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.015),
               frameon=True, fontsize=9)
    fig.text(0.5, 0.065, "25 equal-width bins; class-normalized fractions averaged over three fixed checkpoints.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.115, 1, 1))
    save(fig, out, "figure_r2_score_distributions")


def reliability_figure(root: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    cases = (("ffpp", "c40", 112, "(a) FF++ c40@112"),
             ("celebdf", "native", 112, "(b) Celeb-DF v2 @112"))
    edges = np.linspace(0, 1, 11)
    for ax, (dataset, compression, resolution, title) in zip(axes, cases):
        ax.plot([0, 1], [0, 1], color="0.4", linestyle=":", lw=1.4, label="Perfect calibration")
        for regime in ("standard", "compression_resolution_aware"):
            # Aggregate per-bin predicted and observed class frequencies over three checkpoints.
            buckets = {b: [0.0, 0.0, 0] for b in range(10)}
            for seed in SEEDS:
                d = load(root, dataset, regime, seed)
                d = d[d.resolution == resolution]
                if dataset == "ffpp":
                    d = d[d.compression == compression]
                score = d.score.to_numpy(float)
                labels = d.label.to_numpy(int)
                idx = np.minimum(np.searchsorted(edges, score, side="right") - 1, 9)
                for b in range(10):
                    mask = idx == b
                    buckets[b][0] += float(score[mask].sum())
                    buckets[b][1] += float(labels[mask].sum())
                    buckets[b][2] += int(mask.sum())
            observed = [(v[0]/v[2], v[1]/v[2]) for v in buckets.values() if v[2]]
            x, y = zip(*observed)
            ax.plot(x, y, marker="o", markersize=4, linewidth=1.7, color=COLORS[regime],
                    label=NAMES[regime])
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted fake probability")
    axes[0].set_ylabel("Observed fake fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=3, frameon=True, fontsize=9)
    fig.text(0.5, 0.09, "Marker area reflects bin support within each regime; sparse bins are less reliable.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    save(fig, out, "figure_r2_reliability")


def word_table(summary: pd.DataFrame, output: Path) -> None:
    # Editable Word table, rather than image-based tables. Standalone insertable
    # supplement so the supplied V6 document remains untouched.
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(11.69)
    section.page_height = Inches(8.27)
    section.left_margin = section.right_margin = Inches(0.65)
    doc.add_heading("Supplementary Table S5. Prediction bias and operating-point diagnostics", 1)
    doc.add_paragraph("Mean across three fixed training seeds (42, 123, 2026). Predictions use the original FF++ validation-selected thresholds; no test-time threshold tuning.")
    table = doc.add_table(rows=1, cols=10)
    table.style = "Table Grid"
    heads = ["Dataset", "Condition", "Regime", "Fake rate", "Sensitivity",
             "Specificity", "Balanced acc.", "MCC", "Brier", "AP baseline"]
    for c, label in zip(table.rows[0].cells, heads):
        c.text = label
    # Priority conditions are legible in landscape; full 27-row table remains
    # available in condition_summary.csv for transparency.
    conditions = (("ffpp", "c23", 224), ("ffpp", "c23", 112),
                  ("ffpp", "c40", 224), ("ffpp", "c40", 112),
                  ("celebdf", "native", 112))
    for dataset, compression, resolution in conditions:
        for regime in REGIMES:
            filtered = summary[(summary.dataset == dataset) & (summary.compression == compression)
                               & (summary.resolution == resolution) & (summary.regime == regime)]
            if len(filtered) != 1:
                raise ValueError(f"Missing/duplicate summary: {dataset} {compression} {resolution} {regime}")
            r = filtered.iloc[0]
            vals = [("FF++" if dataset == "ffpp" else "Celeb-DF v2"),
                    (compression + "@" if dataset == "ffpp" else "") + str(resolution),
                    NAMES[regime], *[f"{r[key]:.4f}" for key in (
                        "predicted_fake_rate_mean", "sensitivity_mean", "specificity_mean",
                        "balanced_accuracy_mean", "mcc_mean", "brier_score_mean", "chance_ap")]]
            for cell, value in zip(table.add_row().cells, vals):
                cell.text = value
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(8)
    doc.add_paragraph("AP baseline is the prevalence of manipulated videos: 0.8000 for FF++ and approximately 0.6564 for Celeb-DF v2. Brier score measures probability accuracy and does not isolate calibration. Scores and diagnostics are descriptive, conditional on retained checkpoints.")
    doc.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("results/summaries"))
    parser.add_argument("--summary", type=Path,
                        default=Path("results/revision_2026/class_imbalance_v1/condition_summary.csv"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/revision_2026/class_imbalance_figures_v2"))
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists, refusing overwrite: {args.output_dir}")
    summary = pd.read_csv(args.summary)
    args.output_dir.mkdir(parents=True)
    distribution_figure(args.input_root, args.output_dir)
    reliability_figure(args.input_root, args.output_dir)
    word_table(summary, args.output_dir / "supplementary_table_S5_editable.docx")
    print(f"Created 2 matched-style figures (PDF + PNG) and an editable Word table in {args.output_dir}")
    print("Original manuscript, private predictions, checkpoints, and frozen release unchanged.")


if __name__ == "__main__":
    main()
