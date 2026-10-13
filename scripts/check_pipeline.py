from __future__ import annotations

import py_compile
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import yaml

from src.metrics.classification import binary_metrics, select_youden_threshold
from src.models.xception import create_xception

CONFIG_PATHS = {
    "standard": Path("configs/standard.yaml"),
    "compression_aware": Path("configs/compression_aware.yaml"),
    "compression_resolution_aware": Path("configs/compression_resolution_aware.yaml"),
}


def compile_python_files() -> None:
    files = [REPO_ROOT / "run_experiment.py"] + sorted((REPO_ROOT / "scripts").glob("*.py"))
    files += sorted((REPO_ROOT / "src").rglob("*.py"))
    failures = []
    for path in files:
        try:
            py_compile.compile(str(path), doraise=True)
        except Exception as exc:
            failures.append(f"{path.relative_to(REPO_ROOT)}: {exc}")
    if failures:
        raise RuntimeError("Python compile failures:\n" + "\n".join(failures))
    print(f"[OK] compiled {len(files)} Python files")


def load_configs() -> dict[str, dict]:
    configs = {}
    for name, path in CONFIG_PATHS.items():
        cfg = yaml.safe_load((REPO_ROOT / path).read_text(encoding="utf-8"))
        configs[name] = cfg
    print("[OK] loaded all experiment configs")
    return configs


def check_controlled_configs(configs: dict[str, dict]) -> None:
    standard = configs["standard"]
    for name, cfg in configs.items():
        for section in ("model", "training", "evaluation"):
            if cfg[section] != standard[section]:
                raise ValueError(f"Config drift in {section}: {name} differs from standard")
        if cfg["data"]["manifest"] != standard["data"]["manifest"]:
            raise ValueError(f"Manifest differs in {name}")
        for key in ("train_split", "val_split", "test_split", "validation_compressions", "eval_compressions", "input_size"):
            if cfg["data"].get(key) != standard["data"].get(key):
                raise ValueError(f"Controlled data field {key} differs in {name}")
        if cfg["augmentation"].get("horizontal_flip_prob") != standard["augmentation"].get("horizontal_flip_prob"):
            raise ValueError(f"Horizontal flip policy differs in {name}")

    expected = {
        "standard": (["c23"], [224]),
        "compression_aware": (["c23", "c40"], [224]),
        "compression_resolution_aware": (["c23", "c40"], [224, 160, 112]),
    }
    for name, (compressions, resolutions) in expected.items():
        cfg = configs[name]
        if cfg["data"]["train_compressions"] != compressions:
            raise ValueError(f"Unexpected train_compressions for {name}")
        if cfg["augmentation"]["resolutions"] != resolutions:
            raise ValueError(f"Unexpected resolutions for {name}")
    print("[OK] configs differ only in intended training degradation policy")


def check_model() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_xception(num_classes=2, pretrained=False).to(device).eval()
    x = torch.zeros(1, 3, 224, 224, device=device)
    with torch.no_grad():
        y = model(x)
    if tuple(y.shape) != (1, 2):
        raise ValueError(f"Unexpected Xception output shape: {tuple(y.shape)}")
    print(f"[OK] Xception forward pass on {device}: {tuple(y.shape)}")


def check_metrics() -> None:
    y_true = np.asarray([0, 0, 1, 1], dtype=np.int64)
    y_score = np.asarray([0.05, 0.20, 0.80, 0.95], dtype=np.float64)
    threshold = select_youden_threshold(y_true, y_score)
    metrics = binary_metrics(y_true, y_score, threshold=threshold)
    if metrics["roc_auc"] != 1.0:
        raise ValueError("Metric smoke test failed")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Invalid selected threshold: {threshold}")
    print(f"[OK] metrics + validation threshold smoke test (threshold={threshold:.4f})")


def main() -> int:
    print("=" * 72)
    print("Full experiment code smoke check")
    print("=" * 72)
    compile_python_files()
    configs = load_configs()
    check_controlled_configs(configs)
    check_model()
    check_metrics()
    if not (REPO_ROOT / "scripts" / "generate_outputs.py").exists():
        raise FileNotFoundError("scripts/generate_outputs.py")
    if not (REPO_ROOT / "run_experiment.py").exists():
        raise FileNotFoundError("run_experiment.py")
    print("[OK] one-command runner and output generator present")
    print("Status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
