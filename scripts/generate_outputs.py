from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

EXPERIMENT_ORDER = ["standard", "compression_aware", "compression_resolution_aware"]
EXPERIMENT_LABELS = {
    "standard": "Standard",
    "compression_aware": "Compression-aware",
    "compression_resolution_aware": "Compression+resolution-aware",
}
MANIPULATIONS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
METRICS = ["roc_auc", "average_precision", "accuracy", "f1", "precision", "recall", "eer"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper-ready FF++ tables and figures.")
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/ffpp_manifest.csv"))
    parser.add_argument("--summaries", type=Path, default=Path("results/summaries"))
    parser.add_argument("--tables", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--paper-tables", type=Path, default=Path("paper/tables"))
    parser.add_argument("--paper-figures", type=Path, default=Path("paper/figures"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    return parser.parse_args()


def fmt_mean_std(mean: float, std: float) -> str:
    if np.isnan(std):
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def load_metric_files(root: Path, seeds: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for experiment in EXPERIMENT_ORDER:
        for seed in seeds:
            path = root / experiment / f"seed_{seed}_ffpp_metrics.csv"
            if not path.exists():
                missing.append(str(path))
                continue
            frame = pd.read_csv(path)
            frames.append(frame)
    if missing:
        raise FileNotFoundError(
            "Missing final evaluation files:\n  " + "\n  ".join(missing)
        )
    return pd.concat(frames, ignore_index=True)


def write_csv_and_latex(df: pd.DataFrame, stem: str, tables: Path, paper_tables: Path) -> None:
    tables.mkdir(parents=True, exist_ok=True)
    paper_tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / f"{stem}.csv", index=False)
    latex = df.to_latex(index=False, escape=True)
    (tables / f"{stem}.tex").write_text(latex, encoding="utf-8")
    (paper_tables / f"{stem}.tex").write_text(latex, encoding="utf-8")


def table_dataset_statistics(manifest_path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    grouped = (
        manifest.groupby(["split", "compression", "manipulation"], as_index=False)
        .agg(frames=("frame_index", "count"), videos=("video_id", "nunique"))
    )
    return grouped.sort_values(["split", "compression", "manipulation"]).reset_index(drop=True)


def table_training_configs() -> pd.DataFrame:
    rows = []
    for experiment in EXPERIMENT_ORDER:
        path = Path("configs") / f"{experiment}.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "experiment": EXPERIMENT_LABELS[experiment],
                "train_compressions": ",".join(cfg["data"]["train_compressions"]),
                "train_resolutions": ",".join(str(x) for x in cfg["augmentation"]["resolutions"]),
                "model": cfg["model"]["name"],
                "epochs": cfg["training"]["epochs"],
                "batch_size": cfg["training"]["batch_size"],
                "learning_rate": cfg["training"]["learning_rate"],
                "weight_decay": cfg["training"]["weight_decay"],
            }
        )
    return pd.DataFrame(rows)


def summarize_metrics(metrics: pd.DataFrame, subset: str) -> pd.DataFrame:
    frame = metrics[metrics["subset"] == subset].copy()
    grouped = frame.groupby(["experiment", "compression", "resolution"])
    records = []
    for (experiment, compression, resolution), group in grouped:
        row: dict[str, object] = {
            "experiment": EXPERIMENT_LABELS.get(experiment, experiment),
            "compression": compression,
            "resolution": int(resolution),
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in METRICS:
            row[metric] = fmt_mean_std(float(group[metric].mean()), float(group[metric].std(ddof=1)))
        records.append(row)
    return pd.DataFrame(records).sort_values(["experiment", "compression", "resolution"])


def manipulation_table(metrics: pd.DataFrame) -> pd.DataFrame:
    frame = metrics[metrics["subset"].isin(MANIPULATIONS)].copy()
    grouped = frame.groupby(["experiment", "subset", "compression", "resolution"])["roc_auc"]
    records = []
    for (experiment, subset, compression, resolution), values in grouped:
        records.append(
            {
                "experiment": EXPERIMENT_LABELS.get(experiment, experiment),
                "manipulation": subset,
                "compression": compression,
                "resolution": int(resolution),
                "roc_auc": fmt_mean_std(float(values.mean()), float(values.std(ddof=1))),
            }
        )
    return pd.DataFrame(records).sort_values(
        ["experiment", "manipulation", "compression", "resolution"]
    )


def robustness_loss_table(metrics: pd.DataFrame) -> pd.DataFrame:
    overall = metrics[metrics["subset"] == "overall"].copy()
    records = []
    for (experiment, seed), group in overall.groupby(["experiment", "seed"]):
        ref = group[(group["compression"] == "c23") & (group["resolution"] == 224)]
        if len(ref) != 1:
            raise ValueError(f"Expected one c23@224 reference for {experiment}, seed={seed}")
        reference = float(ref.iloc[0]["roc_auc"])
        for _, row in group.iterrows():
            auc = float(row["roc_auc"])
            records.append(
                {
                    "experiment": experiment,
                    "seed": int(seed),
                    "compression": row["compression"],
                    "resolution": int(row["resolution"]),
                    "reference_auc": reference,
                    "roc_auc": auc,
                    "absolute_loss": reference - auc,
                    "retention": auc / reference if reference != 0 else np.nan,
                }
            )
    raw = pd.DataFrame(records)
    grouped = raw.groupby(["experiment", "compression", "resolution"])
    output = []
    for (experiment, compression, resolution), group in grouped:
        output.append(
            {
                "experiment": EXPERIMENT_LABELS.get(experiment, experiment),
                "compression": compression,
                "resolution": int(resolution),
                "auc_loss": fmt_mean_std(float(group["absolute_loss"].mean()), float(group["absolute_loss"].std(ddof=1))),
                "retention": fmt_mean_std(float(group["retention"].mean()), float(group["retention"].std(ddof=1))),
            }
        )
    return pd.DataFrame(output).sort_values(["experiment", "compression", "resolution"])


def save_figure(fig, stem: str, figures: Path, paper_figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    paper_figures.mkdir(parents=True, exist_ok=True)
    for folder in (figures, paper_figures):
        fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_pipeline(figures: Path, paper_figures: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis("off")
    labels = [
        "FF++ c23/c40\nvideos",
        "16 uniform\nframes/video",
        "InsightFace\nface crop",
        "Training policy\nT1 / T2 / T3",
        "Xception\nfixed architecture",
        "6 test\nconditions",
        "Video mean\nprobability",
        "Metrics / tables\n/ figures",
    ]
    xs = np.linspace(0.06, 0.94, len(labels))
    for i, (x, label) in enumerate(zip(xs, labels)):
        ax.text(
            x, 0.5, label, ha="center", va="center", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="black"), fontsize=9,
        )
        if i < len(labels) - 1:
            ax.annotate(
                "", xy=(xs[i + 1] - 0.055, 0.5), xytext=(x + 0.055, 0.5),
                xycoords=ax.transAxes, textcoords=ax.transAxes,
                arrowprops=dict(arrowstyle="->", lw=1.5),
            )
    ax.set_title("Experimental pipeline", fontsize=13)
    save_figure(fig, "figure1_pipeline", figures, paper_figures)


def figure_auc_vs_resolution(metrics: pd.DataFrame, figures: Path, paper_figures: Path) -> None:
    overall = metrics[metrics["subset"] == "overall"].copy()
    means = (
        overall.groupby(["experiment", "compression", "resolution"], as_index=False)["roc_auc"].mean()
    )
    for compression in ("c23", "c40"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for experiment in EXPERIMENT_ORDER:
            part = means[(means["experiment"] == experiment) & (means["compression"] == compression)]
            part = part.sort_values("resolution", ascending=False)
            ax.plot(part["resolution"], part["roc_auc"], marker="o", label=EXPERIMENT_LABELS[experiment])
        ax.set_xlabel("Effective face resolution before resize")
        ax.set_ylabel("Video-level ROC-AUC")
        ax.set_title(f"ROC-AUC versus resolution ({compression})")
        ax.set_xticks([224, 160, 112])
        ax.invert_xaxis()
        ax.grid(True, alpha=0.25)
        ax.legend()
        save_figure(fig, f"figure2_auc_vs_resolution_{compression}", figures, paper_figures)


def figure_training_comparison(metrics: pd.DataFrame, figures: Path, paper_figures: Path) -> None:
    overall = metrics[metrics["subset"] == "overall"].copy()
    means = (
        overall.groupby(["experiment", "compression", "resolution"], as_index=False)["roc_auc"].mean()
    )
    conditions = [(c, r) for c in ("c23", "c40") for r in (224, 160, 112)]
    x = np.arange(len(conditions))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, experiment in enumerate(EXPERIMENT_ORDER):
        vals = []
        for compression, resolution in conditions:
            match = means[
                (means["experiment"] == experiment)
                & (means["compression"] == compression)
                & (means["resolution"] == resolution)
            ]
            vals.append(float(match.iloc[0]["roc_auc"]))
        ax.bar(x + (idx - 1) * width, vals, width=width, label=EXPERIMENT_LABELS[experiment])
    ax.set_xticks(x, [f"{c}\n{r}" for c, r in conditions])
    ax.set_xlabel("Compression / effective resolution")
    ax.set_ylabel("Video-level ROC-AUC")
    ax.set_title("Training strategy across degradation conditions")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    save_figure(fig, "figure3_training_comparison", figures, paper_figures)


def write_summary_json(metrics: pd.DataFrame, output: Path, seeds: list[int]) -> None:
    payload = {
        "seeds": seeds,
        "experiments": EXPERIMENT_ORDER,
        "conditions": ["c23@224", "c23@160", "c23@112", "c40@224", "c40@160", "c40@112"],
        "metric_rows": int(len(metrics)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    metrics = load_metric_files(args.summaries, args.seeds)

    table1 = table_dataset_statistics(args.manifest)
    table2 = table_training_configs()
    table3 = summarize_metrics(metrics, "overall")
    table4 = manipulation_table(metrics)
    robustness = robustness_loss_table(metrics)

    write_csv_and_latex(table1, "table1_dataset_statistics", args.tables, args.paper_tables)
    write_csv_and_latex(table2, "table2_training_configurations", args.tables, args.paper_tables)
    write_csv_and_latex(table3, "table3_ffpp_main_results", args.tables, args.paper_tables)
    write_csv_and_latex(table4, "table4_manipulation_results", args.tables, args.paper_tables)
    write_csv_and_latex(robustness, "table_robustness_loss", args.tables, args.paper_tables)

    figure_pipeline(args.figures, args.paper_figures)
    figure_auc_vs_resolution(metrics, args.figures, args.paper_figures)
    figure_training_comparison(metrics, args.figures, args.paper_figures)

    write_summary_json(metrics, args.summaries / "final_output_manifest.json", args.seeds)
    print("Generated paper-ready tables and figures.")
    print(f"Tables:  {args.tables}")
    print(f"Figures: {args.figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
