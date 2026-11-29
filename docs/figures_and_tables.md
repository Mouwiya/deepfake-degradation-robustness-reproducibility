# Published-study table and figure index

This document maps the article’s published tables and figures to the corresponding repository files and scripts. It also identifies analyses that require individual-video predictions or source metadata that are not redistributed.

The public source repository intentionally excludes manuscripts, reviewer correspondence, checkpoint binaries, individual-video predictions and restricted media.

## Main manuscript

| Item | Expected role | Public source | Verification |
|---|---|---|---|
| Table 1 | Dataset statistics | `results/tables/table1_dataset_statistics.csv` | SHA-equivalent to private research copy |
| Table 2 | Training configurations | `results/tables/table2_training_configurations.csv` | SHA-equivalent |
| Table 3 | FF++ video-level deepfake detection across six compression/resolution conditions | `results/tables/table3_ffpp_main_results.csv` | SHA-equivalent |
| Table 4 | Manipulation-specific results | `results/tables/table4_manipulation_results.csv` | SHA-equivalent |
| Table 5 | Celeb-DF v2 external evaluation | `results/tables/table5_celebdf_external_validation.csv` | SHA-equivalent |
| Figure 1 | Experimental pipeline | `results/figures/figure1_pipeline.png` on `main` | Repository export for the publication; compare with publisher version when reusing |
| Figure 2 | Resolution-versus-ROC-AUC | `results/figures/figure2_auc_vs_resolution.png` on `main` | Repository export for the publication; compare with publisher version when reusing |
| Figure 3 | Gain/difference versus Standard | `results/figures/figure3_delta_vs_standard.png` on `main` | Repository export for the publication; compare with publisher version when reusing |

## Supplementary evidence

| Item | Subject | Available public inputs or script | Remaining limitation |
|---|---|---|---|
| Table S1–S3 | Secondary AP, accuracy, F1, precision, recall, EER | `results/supplementary_tables/table_S1.png` through `table_S3.png`; underlying metrics in public CSVs | Final manuscript contains these tables; uploaded screenshot files not yet pixel-matched |
| Table S4 | Held-out effective resolutions and separate CRF-32 | `results/supplementary_tables/table_S4_panel_A_heldout_resolution.csv`, `table_S4_panel_B_crf32.csv` | Direct transcription of accepted-manuscript Table S4 panels, checked against source aggregates |
| Table S5 | Class prevalence, bias, operating points/calibration diagnostics | `results/supplementary_tables/table_S5_prediction_bias.csv`, `scripts/plot_class_imbalance_revision.py` | Accepted-manuscript aggregate table released; regenerating from individual predictions requires withheld data |
| Figure S1 | Class-conditional predicted-score distributions | `results/supplementary_figures/figure_S1.png`, `scripts/plot_class_imbalance_revision.py` | Export available; new generation requires withheld per-video predictions |
| Figure S2 | Ten-bin reliability diagrams | `results/supplementary_figures/figure_S2.png`, `scripts/plot_class_imbalance_revision.py` | Export available; new generation requires withheld per-video predictions |
| Figure S3 | Saved face-crop dimensions | `results/supplementary_figures/figure_S3.png`, `scripts/plot_face_crop_dimensions_revision.py` | Export available; new generation requires withheld metadata |
| Figure S4 | Manipulation-specific performance | `results/supplementary_figures/figure_S4.png`, `scripts/plot_manipulation_robustness_s4.py` | Source data public, visual similarity screening completed against author proof |
| Figure S5 | Held-out 192/136 effective-resolution sensitivity | `results/supplementary_figures/figure_S5.png`, `scripts/plot_heldout_resolution_s5.py` | Source data public, visual similarity screening completed against author proof |
| Figure S6 | Independent c23-derived H.264 CRF-32 sensitivity | `results/supplementary_figures/figure_S6.png`, `scripts/plot_crf32_sensitivity_s6.py` | Source data public, visual similarity screening completed against author proof |

## Generation notes

From the repository root in a properly provisioned Python environment, inspect command options first:

```bash
python scripts/plot_manipulation_robustness_s4.py --help
python scripts/plot_heldout_resolution_s5.py --help
python scripts/plot_crf32_sensitivity_s6.py --help
```

These scripts read existing *aggregate* CSVs and avoid overwriting prior output directories. Their presence does not establish that the generated images match the accepted manuscript exports.

`scripts/plot_class_imbalance_revision.py` and `scripts/plot_face_crop_dimensions_revision.py` are published as analysis code, but cannot be run from the public snapshot without locally regenerated/private source inputs. The public repository must not claim all figures can be independently regenerated from public aggregate outputs.

## Reproducibility and provenance

- The public numerical CSVs provide article-level aggregate findings; the source datasets and individual predictions are not redistributed.
- Aggregated statistics are not substitutes for withheld paired per-video predictions; re-evaluation of bootstrap intervals requires those private predictions or regeneration through authorized source data and checkpoints.
- `docs/provenance/` includes the historical multiplicity, CRF-32 and hash-only local-audit metadata. Audit-time software/hardware details are **not necessarily** the original training environment.
- `v1.0.0-reproducibility` identifies an earlier repository snapshot; the current `main` branch includes later publication companion materials.
