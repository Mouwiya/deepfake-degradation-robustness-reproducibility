"""Check published figure exports against image fingerprints from V14 accepted manuscript.

Reads nine local PNG files only; never copies/publishes the manuscript.
An image fingerprint is a screening check, NOT proof of pixel identity.
Run from repo root: python scripts/verify_v14_figures.py
Requires Pillow (PIL); image identity must still be visually reviewed.
"""
from __future__ import annotations

from pathlib import Path

try:
    from PIL import Image, ImageOps
except ImportError as exc:
    raise SystemExit("Install Pillow in your environment: python -m pip install Pillow") from exc

ROOT = Path(__file__).resolve().parents[1]

# Perceptual difference hashes computed from embedded images in the supplied
# V14 revised manuscript, without redistributing that manuscript.
REFERENCE = {
    "results/figures/figure1_pipeline.png": "b296b69696f8d098",
    "results/figures/figure2_auc_vs_resolution.png": "c44863301a13c6c4",
    "results/figures/figure3_delta_vs_standard.png": "c1416515150105b1",
    "results/supplementary_figures/figure_S1.png": "551111cc1113cc70",
    "results/supplementary_figures/figure_S2.png": "c463461c3bcccc68",
    "results/supplementary_figures/figure_S3.png": "cc115098a953e968",
    "results/supplementary_figures/figure_S4.png": "ce8a82a6acedef60",
    "results/supplementary_figures/figure_S5.png": "c48c62111682cc68",
    "results/supplementary_figures/figure_S6.png": "cc0908a9aaa9ce74",
}


def dhash(path: Path) -> int:
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw).convert("L").resize((9, 8), Image.Resampling.BICUBIC)
        pixels = list(img.getdata())
    h = 0
    for y in range(8):
        for x in range(8):
            h = (h << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return h


def main() -> int:
    print("V14 embedded-figure fingerprint comparison (64-bit dHash)")
    missing = []
    review = []
    for rel, expected in REFERENCE.items():
        path = ROOT / rel
        if not path.exists():
            print(f"MISSING  {rel}")
            missing.append(rel)
            continue
        observed = dhash(path)
        distance = (observed ^ int(expected, 16)).bit_count()
        # Low distance suggests visually similar structure, not byte-identical media.
        flag = "LIKELY MATCH" if distance <= 8 else "REVIEW"
        print(f"{flag:12s} dHash distance={distance:2d}/64  {rel}")
        if distance > 8:
            review.append(rel)
    if missing or review:
        print("ACTION: inspect REVIEW items side-by-side with manuscript V14.")
        return 1
    print("All fingerprints are similar. Visual and rights review still required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
