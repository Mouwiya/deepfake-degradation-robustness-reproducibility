"""Compare nine local figure exports with original embedded images in V14 DOCX.

Usage:
    python scripts/verify_v14_figures.py "C:\\path\\to\\V14-JIMC-0031-2026_Revised_Manuscript .docx"

Reads the manuscript locally; never copies or publishes it. This compares visual
content, not publisher layout or rights. Do not place the DOCX in the public repo.
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

try:
    from PIL import Image, ImageChops, ImageOps
except ImportError as exc:
    raise SystemExit("Install Pillow: python -m pip install Pillow") from exc

ROOT = Path(__file__).resolve().parents[1]

# Verified by inspecting the media inside the user-supplied V14 DOCX.
# image1 is an ORCID icon; image2 is the journal masthead, so both excluded.
FIGURES = {
    "Figure 1": ("word/media/image3.png", "results/figures/figure1_pipeline.png"),
    "Figure 2": ("word/media/image4.jpeg", "results/figures/figure2_auc_vs_resolution.png"),
    "Figure 3": ("word/media/image5.png", "results/figures/figure3_delta_vs_standard.png"),
    "Figure S1": ("word/media/image6.png", "results/supplementary_figures/figure_S1.png"),
    "Figure S2": ("word/media/image7.png", "results/supplementary_figures/figure_S2.png"),
    "Figure S3": ("word/media/image8.png", "results/supplementary_figures/figure_S3.png"),
    "Figure S4": ("word/media/image9.png", "results/supplementary_figures/figure_S4.png"),
    "Figure S5": ("word/media/image10.png", "results/supplementary_figures/figure_S5.png"),
    "Figure S6": ("word/media/image11.png", "results/supplementary_figures/figure_S6.png"),
}


def dhash(image: Image.Image) -> int:
    small = ImageOps.exif_transpose(image).convert("L").resize(
        (9, 8), Image.Resampling.BICUBIC
    )
    p = list(small.getdata())
    out = 0
    for y in range(8):
        for x in range(8):
            out = (out << 1) | (p[y * 9 + x] > p[y * 9 + x + 1])
    return out


def visual_mae(a: Image.Image, b: Image.Image) -> float:
    # Coarse comparison at common raster size; JPEG and PNG may differ slightly.
    shape = (512, 288)
    aa = ImageOps.fit(a.convert("RGB"), shape)
    bb = ImageOps.fit(b.convert("RGB"), shape)
    diff = ImageChops.difference(aa, bb)
    import PIL.ImageStat
    return sum(PIL.ImageStat.Stat(diff).mean) / (3 * 255)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", type=Path, help="Local V14 DOCX filename")
    args = parser.parse_args()
    if not args.manuscript.is_file():
        print("ERROR: manuscript not found:", args.manuscript)
        return 2
    issues = []
    try:
        with zipfile.ZipFile(args.manuscript) as source:
            print("Figure | dHash distance | coarse pixel difference | exact pixels | status")
            for label, (media, rel) in FIGURES.items():
                path = ROOT / rel
                if not path.exists() or media not in source.namelist():
                    print(f"{label:10} | MISSING: {media} or {rel}")
                    issues.append(label)
                    continue
                with Image.open(io.BytesIO(source.read(media))) as embedded, Image.open(path) as export:
                    dist = (dhash(embedded) ^ dhash(export)).bit_count()
                    diff = visual_mae(embedded, export)
                    exact = (embedded.size == export.size
                             and embedded.convert("RGB").tobytes() == export.convert("RGB").tobytes())
                # No heuristic can certify equivalence: report all measurements,
                # and flag large differences for side-by-side human inspection.
                status = "REVIEW" if dist > 8 or diff > 0.10 else "SIMILAR"
                print(f"{label:10} | {dist:2}/64          | {diff:7.3%}                | {exact!s:5}        | {status}")
                if status == "REVIEW":
                    issues.append(label)
    except (OSError, zipfile.BadZipFile) as exc:
        print("ERROR reading manuscript:", exc)
        return 2
    if issues:
        print("Visual inspection required for:", ", ".join(issues))
        return 1
    print("No major differences flagged. Review image labels and rights before release.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
