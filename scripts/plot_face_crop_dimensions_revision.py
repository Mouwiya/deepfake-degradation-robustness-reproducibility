"""Supplementary Figure S3: dimensions of original saved face crops.

Descriptive crop-level distributions; multiple crops belong to the same video.
Reads existing private metadata and JPG headers. Never saves images or video IDs.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

SOURCES = (
    ("FF++ c23", "ffpp", "c23", Path("data/metadata/ffpp_face_extraction.csv")),
    ("FF++ c40", "ffpp", "c40", Path("data/metadata/ffpp_face_extraction.csv")),
    ("Celeb-DF v2", "celebdf", "native", Path("data/metadata/celebdf_face_extraction.csv")),
)
COLORS = ("C0", "C1", "C2")


def locate(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute() or path.is_file():
        return path
    return root / path


def dimensions(root: Path, dataset: str, condition: str, metadata: Path):
    widths, heights = [], []
    missing = unreadable = 0
    with (root / metadata).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["status"] != "ok":
                continue
            if dataset == "ffpp" and row["compression"] != condition:
                continue
            path = locate(row["crop_path"], root)
            if not row["crop_path"] or not path.is_file():
                missing += 1
                continue
            try:
                with Image.open(path) as img:
                    w, h = img.size
                if w <= 0 or h <= 0:
                    raise ValueError("Nonpositive image dimension")
                widths.append(w)
                heights.append(h)
            except (OSError, ValueError):
                unreadable += 1
    if not widths or missing or unreadable:
        raise RuntimeError(f"{dataset}/{condition}: n={len(widths)} missing={missing} unreadable={unreadable}")
    return widths, heights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("results/revision_2026/face_crop_figures_v1"))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output_dir}")
    groups = [dimensions(root, dataset, condition, metadata)
              for _, dataset, condition, metadata in SOURCES]
    labels = [item[0] for item in SOURCES]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, index, ylabel, title in zip(
        axes, (0, 1), ("Crop width (pixels)", "Crop height (pixels)"),
        ("(a) Original crop width", "(b) Original crop height")
    ):
        data = [group[index] for group in groups]
        bp = ax.boxplot(data, positions=(1, 2, 3), widths=0.54,
                        patch_artist=True, showfliers=False, whis=(5, 95),
                        medianprops={"color": "black", "linewidth": 1.7},
                        whiskerprops={"linewidth": 1.3},
                        capprops={"linewidth": 1.3})
        for patch, color in zip(bp["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
            patch.set_edgecolor(color)
        ax.set_xticks((1, 2, 3), labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
    handles = [Patch(facecolor=color, edgecolor=color, alpha=0.55, label=label)
               for label, color in zip(labels, COLORS)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025),
               ncol=3, frameon=True)
    fig.text(0.5, 0.115,
             "Boxes: 25th–75th percentiles; middle line: median; whiskers: 5th–95th percentiles.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    args.output_dir.mkdir(parents=True)
    for extension in ("png", "pdf"):
        fig.savefig(args.output_dir / f"figure_S3_original_face_crop_dimensions.{extension}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    for label, group in zip(labels, groups):
        print(f"{label}: {len(group[0]):,} saved crops measured")
    print(f"Saved Figure S3 PNG and PDF to {args.output_dir}")
    print("Original images, metadata, manuscript, and frozen public-release tag unchanged.")


if __name__ == "__main__":
    main()
