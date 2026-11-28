# JIMC accepted-paper reproducibility release audit

Audit date: 2026-11-28. Repository: `Mouwiya/deepfake-degradation-robustness-reproducibility`. This document inventories public-release readiness; it is **not** proof of independent full reproduction or journal publication.

## Publication boundary

- Keep the original working repository `Mouwiya/deepfake-robustness` private.
- Release only vetted code, configurations, aggregate results, final figures, documentation and references.
- Do **not** import the original working repository's Git history.
- Exclude manuscript drafts, editorial/reviewer correspondence, AI-detection reports, per-video predictions, private manifests/paths, videos, face crops, checkpoint weights and access credentials.
- Dataset rights remain with the FF++ and Celeb-DF v2 providers. This code release grants no rights over those datasets.

## Verified release inventory at audit

The current `main` tree has 48 tracked files:

- Three training policy YAML configurations.
- Experiment runner, preprocessing, training, evaluation, bootstrap and three revision-analysis scripts.
- Dataset/model/preprocessing/metric utilities, environment guide and dataset access guide.
- Five main aggregate result tables (`results/tables/table1_*.csv` through `table5_*.csv`).
- Aggregate revision evidence for 12-comparison FF++ bootstrap multiplicity, held-out effective resolutions 192/136, and c23-derived H.264 CRF-32.
- No manuscript drafts, reviewer-response records, source videos, face images, model checkpoint binaries or per-video prediction files in the tracked `main` tree.

The 13 commits in `main` have release-focused messages and were created for this clean repository; no old manuscript/reviewer-file history was identified in the inspected commit list. A tracked-file and commit-list review is **not** a comprehensive secrets scan of every historical Git blob.

## Confirmed results to preserve

- FF++ c23@224: mean video ROC-AUC Standard 0.9903, Compression-Aware 0.9853, Compression+Resolution-Aware 0.9834.
- FF++ c40@112: mean video ROC-AUC Standard 0.7370, Compression-Aware 0.9087, Compression+Resolution-Aware 0.9432.
- Combined minus Standard at c40@112: approximately +0.20618; Bonferroni-adjusted paired test-video bootstrap interval [+0.15120, +0.26364], conditional on fixed trained checkpoints.
- FF++ official source split 720/140/140; 57,597 logical training items; seeds 42, 123, 2026.
- External Celeb-DF v2 testing used 518 videos with native encodings; synthetic effective-resolution transformations are not new codec conditions.

## Gaps before marking the release as complete

1. **Final manuscript figures:** no figure image or PDF is currently tracked in the clean repository. The working repository contains older main-figure exports, but these must be compared with the accepted manuscript before inclusion. Do not substitute preliminary plots for final figures.
2. **Supplementary S1–S6 figures and tables:** confirm the exact final files and numerical values against the accepted version, then add only approved aggregate outputs and plots. Do not claim all supplementary outputs are present until inspected.
3. **Provenance:** include a final, redacted manifest linking each public table/figure to its generating script and source aggregate CSV; note when output regeneration requires withheld per-video data.
4. **Reproduction completeness:** smoke checks were performed on the development environment; a clean-environment, end-to-end independent reproduction is not verified.
5. **Citation and licence:** add the final article DOI/bibliography when assigned; choose and review a code-only licence. Never imply FF++/Celeb-DF media are covered by it.
6. **Security and history:** run a local secrets scan over all commits and inspect generated CSV/JSON contents for paths, tokens, and personal/private identifiers before switching visibility.
7. **Final publication:** create an annotated version tag/release that refers to the finished accepted-paper snapshot. The existing `v1.0.0-reproducibility` tag currently points to the October 13 code/results snapshot; do not silently move it.

## Release verification commands

```bash
git ls-files
git log --oneline --all
git grep -n -I -E 'password|api[_-]?key|secret|token|BEGIN .*PRIVATE KEY' -- . ':!docs/*' || true
python -m pip check
python scripts/check_pipeline.py
```

The text search above is only an additional check: use a purpose-built secret scanner (e.g. Gitleaks) against all refs and review potential findings manually. Do not publish solely because these commands pass.

**Status:** clean-source release candidate, **not yet approved as a complete accepted-manuscript figure-and-supplement package**.
