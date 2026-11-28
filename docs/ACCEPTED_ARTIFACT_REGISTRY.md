# Accepted-paper tables and figures: source registry

**Status:** source/data inventory verified against the private research archive on 2026-11-28; the exact accepted Word/PDF manuscript artwork is **not available in the connected project files** and thus visual equivalence of exported figures cannot yet be certified. Do not label historical figure exports as the final accepted versions without inspection.

The public source repository intentionally excludes manuscripts, reviewer correspondence, checkpoint binaries, individual-video predictions and restricted media.

## Main manuscript

| Item | Expected role | Public source | Verification |
|---|---|---|---|
| Table 1 | Dataset statistics | `results/tables/table1_dataset_statistics.csv` | SHA-equivalent to private research copy |
| Table 2 | Training configurations | `results/tables/table2_training_configurations.csv` | SHA-equivalent |
| Table 3 | FF++ main retrieval? No: **video-level deepfake detection** across six compression/resolution conditions | `results/tables/table3_ffpp_main_results.csv` | SHA-equivalent |
| Table 4 | Manipulation-specific results | `results/tables/table4_manipulation_results.csv` | SHA-equivalent |
| Table 5 | Celeb-DF v2 external evaluation | `results/tables/table5_celebdf_external_validation.csv` | SHA-equivalent |
| Figure 1 | Experimental pipeline | Final accepted image **not identified** | Private archive has `paper/figures/figure1_pipeline.png` and a second export under `results/figures/`; inspect before release |
| Figure 2 | Resolution-versus-ROC-AUC | Final accepted image **not identified** | Private archive has multiple versions; inspect before release |
| Figure 3 | Gain/difference versus Standard | Final accepted image **not identified** | Private archive has multiple versions; inspect before release |

## Supplementary evidence

| Item | Subject | Available public inputs or script | Remaining limitation |
|---|---|---|---|
| Table S1–S3 | Secondary AP, accuracy, F1, precision, recall, EER | Metrics occur in public Table 3 and Table 5, and manipulation result table; **exact accepted supplementary layout not verified** | Obtain final supplemental tables or accepted manuscript and match row ordering/captions |
| Table S4 | Held-out effective resolutions and separate CRF-32 | `results/revision_2026/heldout_resolution/analysis/*.csv`, `results/revision_2026/compression_analysis/*.csv` | Exact accepted S4 formatted table not yet verified |
| Table S5 | Class prevalence, bias, operating points/calibration diagnostics | `scripts/plot_class_imbalance_revision.py` | Depends on withheld per-video scores; final S5 numeric table not released |
| Figure S1 | Class-conditional predicted-score distributions | `scripts/plot_class_imbalance_revision.py` | Requires withheld per-video predictions; export unavailable |
| Figure S2 | Ten-bin reliability diagrams | `scripts/plot_class_imbalance_revision.py` | Requires withheld per-video predictions; export unavailable |
| Figure S3 | Saved face-crop dimensions | `scripts/plot_face_crop_dimensions_revision.py` | Requires withheld frame/crop metadata; export unavailable |
| Figure S4 | Manipulation-specific performance | `scripts/plot_manipulation_robustness_s4.py`, `results/tables/table4_manipulation_results.csv` | Source script + aggregate data now present; exact export remains to be verified |
| Figure S5 | Held-out 192/136 effective-resolution sensitivity | `scripts/plot_heldout_resolution_s5.py`, `results/revision_2026/heldout_resolution/analysis/*.csv` | Source script + aggregate data now present; exact export remains to be verified |
| Figure S6 | Independent c23-derived H.264 CRF-32 sensitivity | `scripts/plot_crf32_sensitivity_s6.py`, `results/revision_2026/compression_analysis/*.csv` | Source script + aggregate data now present; exact export remains to be verified |

## Generation notes

From the repository root in a properly provisioned Python environment, inspect command options first:

```bash
python scripts/plot_manipulation_robustness_s4.py --help
python scripts/plot_heldout_resolution_s5.py --help
python scripts/plot_crf32_sensitivity_s6.py --help
```

These scripts read existing *aggregate* CSVs and avoid overwriting prior output directories. Their presence does not establish that the generated images match the accepted manuscript exports.

`scripts/plot_class_imbalance_revision.py` and `scripts/plot_face_crop_dimensions_revision.py` are published as analysis code, but cannot be run from the public snapshot without locally regenerated/private source inputs. The public repository must not claim all figures can be independently regenerated from public aggregate outputs.

## Integrity and provenance

- The five main public CSVs and the multiplicity, held-out-resolution and CRF-32 CSVs were compared with corresponding objects in the private research archive by Git blob SHA and matched.
- Aggregated statistics are not substitutes for withheld paired per-video predictions; re-evaluation of bootstrap intervals requires those private predictions or regeneration through authorized source data and checkpoints.
- `docs/provenance/` includes the historical multiplicity, CRF-32 and hash-only local-audit metadata. Audit-time software/hardware details are **not necessarily** the original training environment.
- Preserve the previously published `v1.0.0-reproducibility` tag without moving it. A new tag should identify any approved final journal snapshot.
