# Robust Deepfake Video Detection under Compression and Resolution Degradation

**Public code and aggregate-evidence companion** for the paper *Robust Deepfake Video Detection under Compression and Resolution Degradation*, accepted in the [Journal of Intelligent Media Computing (JIMC)](https://jimc.upm.edu.my/), Volume 1, Issue 2 (2026). This is a controlled experimental study, not a dataset release or a claim of universal deployment robustness.

**Journal:** [Journal of Intelligent Media Computing](https://jimc.upm.edu.my/) · **Article DOI (author proof):** [10.47836/jimc.1.2.02](https://doi.org/10.47836/jimc.1.2.02) · **Manuscript:** JIMC-0031-2026

## Author and publication information

**Author and corresponding author:** **Mouwiya S. A. Al-Qaisieh**  
**Affiliation (as printed in the JIMC author proof):** Abdul Aziz Al Ghurair School of Advanced Computing (ASAC), Luminus Technical University College (LTUC), Amman, Jordan  
**Academic contact:** [mo.alqaisieh@ltuc.edu.jo](mailto:mo.alqaisieh@ltuc.edu.jo)  
**GitHub:** [Mouwiya](https://github.com/Mouwiya)

The author works in artificial intelligence, machine learning and computer vision, including robustness and evaluation of deep-learning systems. This repository represents the author's reproducibility materials for the research article, not an official JIMC journal repository.

| Publication detail | Information |
| --- | --- |
| Article | *Robust Deepfake Video Detection under Compression and Resolution Degradation* |
| Author | Mouwiya S. A. Al-Qaisieh |
| Journal | [Journal of Intelligent Media Computing (JIMC)](https://jimc.upm.edu.my/) |
| Publisher | UPM Press, Universiti Putra Malaysia |
| Volume / issue | **1(2), 2026** |
| Pages (author proof) | **233–279** |
| DOI (author proof) | [10.47836/jimc.1.2.02](https://doi.org/10.47836/jimc.1.2.02) |
| Manuscript ID | **JIMC-0031-2026** (accepted revision **R2**) |
| Acceptance date | **28 November 2026** |
| Publication status | Accepted; final production/publication metadata subject to journal confirmation |
| Journal website | [jimc.upm.edu.my](https://jimc.upm.edu.my/) |
| Code licence | [MIT](LICENSE) for the original research software, subject to third-party rights |

**Suggested article citation (provisional, from author proof):** Al-Qaisieh, M. S. A. (2026). Robust deepfake video detection under compression and resolution degradation. *Journal of Intelligent Media Computing, 1*(2), 233–279. https://doi.org/10.47836/jimc.1.2.02

*Bibliographic details above reflect the author proof; confirm against the journal's final published version before treating them as definitive. Original datasets, faces and third-party materials are not owned or distributed by the author.*

## Research design

Three `timm legacy_xception` training regimes are compared on FaceForensics++ (FF++):

| Training regime | Training compression views | Effective face resolutions |
| --- | --- | --- |
| Standard | c23 | 224 |
| Compression-aware | c23 and c40 | 224 |
| Compression + resolution-aware | c23 and c40 | 224, 160, 112 |

The regimes share **57,597 logical training anchors**, training hyperparameters, 15 epochs, and random seeds **42, 123, 2026**. The **diversity and distribution of image views differ**; equal anchors and optimizer-step budget do not imply equal training information. Inference uses video-level aggregation. The FF++ test subset has 700 videos (140 real and 560 manipulated); the independent Celeb-DF v2 test subset has 518 videos (178 real and 340 fake).

## Selected findings

Mean FF++ video ROC-AUC across three seeds, as published in [Table 3](results/tables/table3_ffpp_main_results.csv):

| FF++ test condition | Standard | Compression-aware | Compression + resolution-aware |
| --- | ---: | ---: | ---: |
| c23, effective resolution 224 | **0.9903** | 0.9853 | 0.9834 |
| c40, effective resolution 112 | 0.7370 | 0.9087 | **0.9432** |

For c40 at effective resolution 112, the combined regime minus Standard yields a mean AUC difference of **+0.20618**, with a Bonferroni-adjusted test-video bootstrap interval of **[+0.15120, +0.26364]**, conditional on the nine retained checkpoints ([adjusted intervals](results/revision_2026/ffpp_multiplicity_v1/adjusted_intervals.csv)). The clean c23@224 contrast favors Standard; the analogous combined-minus-Standard difference is **−0.00690**, adjusted interval **[−0.01406, −0.00140]**.

The H.264 CRF-32 condition was independently re-encoded using controlled crop geometry. Its mean video AUCs are approximately 0.9486 (Standard), 0.9515 (compression-aware), and 0.9517 (combined). Paired between-regime intervals include zero; these results **do not establish generalization to unseen codecs or natural low-resolution captures**. The held-out resolutions are simulated effective face resolutions, not independently sourced native low-resolution videos.

## Repository contents

| Location | Contents |
| --- | --- |
| [`configs/`](configs/) | Three controlled training configurations |
| [`src/`](src/) | Dataset, Xception, preprocessing, metrics, reproducibility modules |
| [`scripts/`](scripts/) and [`run_experiment.py`](run_experiment.py) | Preprocessing, training, evaluation, checks, bootstrap and revision analyses |
| [`results/tables/`](results/tables/) | Five aggregate CSV tables corresponding to the manuscript's Tables 1–5 |
| [`results/revision_2026/`](results/revision_2026/) | Aggregate-only multiplicity, held-out resolution, and CRF-32 analyses |
| [Dataset access guide](docs/dataset_access.md) | Official provider links, authorizations, experimental dataset subsets |
| [Environment setup guide](docs/environment_setup.md) | Observed Python/CUDA setup, installation caveats, smoke-test record |

## Getting started

1. Obtain authorized copies of FF++ and, for external evaluation, Celeb-DF v2 from their original providers. **See [Dataset Access](docs/dataset_access.md).**
2. Review [Environment Setup](docs/environment_setup.md). PyTorch and torchvision must be installed separately; the development environment had a documented OpenCV package discrepancy.
3. Set up local dataset paths and manifests for the scripts/configurations; inspect the CLI arguments before running any data processing or model training.
4. From the repository root, check the code and environment with:

```cmd
python -m pip check
python scripts\check_pipeline.py
```

The development-machine smoke test on 2026-10-13 passed compilation, configuration checks, a CUDA Xception forward pass, and metric checks. This is **not** a completed independent installation or full end-to-end retraining validation.

## Reproducibility boundaries

The source datasets belong to third parties. **This repository does not redistribute** source videos, face crops, private manifests, private download credentials, checkpoint binaries, or per-video prediction records. Only aggregate result tables and statistical summaries are released. The public CSV summaries enable inspection of reported numbers but **do not independently permit rerunning prediction-level paired bootstrap analyses**, which require the withheld individual predictions. Full replication additionally requires authorized access to original videos, computing resources, and retraining/evaluation.

The controlled conclusions are conditional on the evaluated datasets, simulated resolution manipulations, implemented preprocessing, and retained trained checkpoints. Results should not be interpreted as proven robustness across arbitrary capture pipelines or unseen codecs.


## Accepted-manuscript figure and supplementary table index

The following materials are included on `main`. Supplementary numerical tables were reviewed against the accepted V14 manuscript. Figure 1 has been confirmed identical to the V14 embedded image locally; other figure exports passed perceptual-similarity screening rather than pixel-identity certification.

- Main figures: [Figures 1–3](results/figures/) (experimental pipeline, resolution sensitivity, paired AUC differences).
- Supplementary figures: [Figures S1–S6](results/supplementary_figures/) (score distributions, reliability, crop dimensions, manipulation-specific robustness, held-out resolutions, CRF-32).
- Supplementary Tables S1–S3: [formatted image exports](results/supplementary_tables/).
- Supplementary Table S4: [Panel A, held-out resolutions](results/supplementary_tables/table_S4_panel_A_heldout_resolution.csv) and [Panel B, H.264 CRF-32](results/supplementary_tables/table_S4_panel_B_crf32.csv).
- Supplementary Table S5: [prediction bias, class imbalance and operating-point metrics](results/supplementary_tables/table_S5_prediction_bias.csv).
- [Figure and table provenance guide](docs/figures_and_tables.md) identifies evidence provenance and which figure-generating scripts require excluded individual predictions.

**Repository versioning:** The current publication companion materials are maintained on `main`. The paper refers to the initial snapshot `v1.0.0-reproducibility`; see the GitHub release/tag history for that earlier version.

## Licence

The original research software and accompanying code documentation in this repository are released under the [MIT License](LICENSE), except where a file indicates a different licence or attribution obligation. Third-party software and model assets retain their own licences. **FaceForensics++ and Celeb-DF v2 source videos, derived face crops, dataset manifests, access credentials and other third-party material are not licensed or redistributed by this repository.** The journal article and externally published figures may be subject to separate publisher rights; this code licence does not override them.

## Citation

When using this study, cite the article using the provisional citation above (and verify the final production metadata after publication). GitHub citation metadata is provided in [CITATION.cff](CITATION.cff). Also cite the original **FaceForensics++** dataset (Rössler et al., 2019) and **Celeb-DF** dataset (Li et al., 2020). Do not attribute ownership of either dataset to this repository.
