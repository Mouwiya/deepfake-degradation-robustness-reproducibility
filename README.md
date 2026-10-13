# Reproducibility Materials: Deepfake Detection under Video Degradation

Research materials for **Robust Deepfake Video Detection under Compression and Resolution Degradation** (Journal of Intelligent Media Computing manuscript).

## Study scope

A controlled comparison of three Xception (`timm legacy_xception`) training regimes:

- Standard: FF++ c23 training views at effective face resolution 224 pixels.
- Compression-aware: paired FF++ c23/c40 training views.
- Compression + resolution-aware: c23/c40 views and effective resolutions 224, 160 and 112 pixels.

All three regimes use 57,597 logical training items, the same architecture and optimizer-step budget, and seeds 42, 123 and 2026. **The distribution and diversity of training views differ**; equal logical sample count does not mean equal training information.

The primary benchmark is FaceForensics++ (FF++); Celeb-DF v2 is used for external evaluation with native encodings and simulated effective-resolution changes.

## Release status

**Release in preparation.** This public repository is being assembled from a separately maintained research workspace. Code, configurations, access instructions and verified aggregate result files will be added only after checking that they are appropriate for public redistribution. Do not yet treat this repository as a self-contained replication package.

Reproduction of full training and video-level evaluation requires authorized acquisition of the original third-party datasets and suitable compute resources. Local model checkpoint binaries, extracted face crops, raw videos and per-video prediction records are **not** included. No dataset ownership is claimed.

## Evidence and interpretation

The principal evaluated FF++ c40@112 contrast is a mean video-level ROC-AUC difference of approximately +0.2062 (combined minus Standard), conditional on the nine retained checkpoints. Supplementary analyses include held-out *simulated* effective resolutions, an independently re-encoded H.264 CRF-32 condition, and multiplicity-adjusted FF++ test-video bootstrap intervals. The CRF-32 between-regime differences are small and their paired intervals include zero. These observations do not establish robustness to all codecs or natural low-resolution captures.

## Intended release contents

- `configs/`: training and evaluation configuration files
- `src/`, `scripts/`, `tests/`: vetted implementation and checks
- `docs/`: experimental protocol, authorized data-access guidance, reproduction limits
- `results/`: verified *aggregate-only* result files and provenance information

## Availability

This repository is a code-and-aggregate-evidence companion, not a redistribution of FaceForensics++ or Celeb-DF v2. Access to those datasets remains governed by their original providers. Model checkpoints and full local prediction data are not part of this public release.

## Citation

Please cite the original FaceForensics++ dataset paper (Rössler et al., 2019), Celeb-DF (Li et al., 2020), and the associated manuscript when a formal publication citation becomes available.
