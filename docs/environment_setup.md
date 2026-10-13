# Environment Setup and Validation

This guide distinguishes **the observed working environment** from a verified fresh installation. The public code was smoke-tested on a Windows CUDA machine on 2026-10-13, but it has not yet been independently installed and fully rerun from an empty environment.

## Observed environment (2026-10-13 audit)

| Component | Observed version / state |
| --- | --- |
| Python | 3.12.8 |
| PyTorch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| CUDA build | 12.1 |
| CUDA available | True |
| timm | 1.0.29 |
| InsightFace | 2.0 |
| onnxruntime | 1.30.0 |
| onnxruntime-gpu | 1.26.0 |
| opencv-python | 4.11.0.86 |
| opencv-python-headless | 5.0.0.93 |
| cv2.__version__ | 5.0.0 |

The observed setup reuses some packages from a system/user Python installation via a development virtual environment. The audit reported `python -m pip check` as `No broken requirements found`.

**Known packaging discrepancy:** The current `requirements.txt` specifies `opencv-python-headless>=4.9,<5`, whereas the observed development environment imports OpenCV 5.0.0 and has both `opencv-python` and `opencv-python-headless` installed at different versions. These distributions share the `cv2` import namespace. A clean-install reproducibility check is still necessary. Do not assume installing both distributions reproduces the audited environment.

**PyTorch is installed separately.** The public `requirements.txt` intentionally does not pin `torch` or `torchvision`. Install a mutually compatible PyTorch/torchvision pair for the target CPU/GPU and operating system, following the official instructions at https://pytorch.org/get-started/locally/ . The versions in the table describe the observed setup, not a general compatibility guarantee.

**Face detection:** The preprocessing scripts depend on InsightFace and ONNX Runtime, plus the appropriate face-detection model assets. Confirm their licensing and installation requirements through the original providers. The current `requirements.txt` does not fully provision this preprocessing stack.

## Suggested steps for an independent installation (not yet validated end-to-end)

1. Use Python 3.12 in a fresh virtual environment.
2. Install a supported PyTorch/torchvision combination appropriate for your machine.
3. Install the packages in `requirements.txt`. Resolve the OpenCV distribution choice in the clean environment; do not install multiple OpenCV wheel flavors unnecessarily.
4. Install InsightFace, ONNX Runtime, and face-detector assets as required for preprocessing, in compliance with their licenses.
5. From the repository root, run the following validation commands:

```cmd
python -m pip check
python scripts\check_pipeline.py
```

The smoke test compiles the source files, checks the three controlled YAML configurations, performs an Xception forward pass with `pretrained=False`, and checks classification metrics and threshold selection. It does **not** check video downloads, real face detection, dataset manifest generation, full training, end-to-end evaluation or exact reproduction of manuscript tables.

## Observed pipeline smoke-test result

On the development machine on 2026-10-13, `python scripts\check_pipeline.py` reported:

```text
[OK] compiled 25 Python files
[OK] loaded all experiment configs
[OK] configs differ only in intended training degradation policy
[OK] Xception forward pass on cuda: (1, 2)
[OK] metrics + validation threshold smoke test (threshold=0.8000)
[OK] one-command runner and output generator present
Status: PASS
```

## Dataset availability and limitations

See [Dataset Access](dataset_access.md). Raw videos, extracted face crops, local private manifests, nine retained checkpoint binaries and per-video predictions are not distributed. Full replication requires authorized dataset access and computation; publication of source code and this smoke-test result does not establish independent full retraining reproducibility.
