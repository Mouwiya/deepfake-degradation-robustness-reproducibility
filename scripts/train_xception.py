from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.datasets.manifest_dataset import FFPPManifestDataset
from src.metrics.classification import aggregate_video_scores, binary_metrics
from src.models.xception import create_xception
from src.utils.reproducibility import seed_everything, seed_worker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Xception on preprocessed FF++ face crops.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None, help="Override config seed.")
    parser.add_argument("--output-root", type=Path, default=Path("results/raw"))
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config: {path}")
    return config


def git_revision() -> dict[str, object]:
    """Return the exact repository revision used for a scientific run."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def class_weights(dataset: FFPPManifestDataset, device: torch.device) -> torch.Tensor:
    counts = Counter(int(row["label"]) for row in dataset.rows)
    if set(counts) != {0, 1}:
        raise ValueError(f"Training split must contain both classes; got {dict(counts)}")
    total = counts[0] + counts[1]
    values = [total / (2.0 * counts[0]), total / (2.0 * counts[1])]
    return torch.tensor(values, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_video_auc(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    keys: list[str] = []
    labels: list[int] = []
    scores: list[float] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        keys.extend(list(batch["video_key"]))
        labels.extend(batch["label"].cpu().numpy().astype(int).tolist())
        scores.extend(probabilities.astype(float).tolist())

    video_scores = aggregate_video_scores(keys, np.asarray(scores, dtype=np.float64))
    video_labels: dict[str, int] = {}
    for key, label in zip(keys, labels, strict=True):
        if key in video_labels and video_labels[key] != label:
            raise ValueError(f"Inconsistent labels for {key}")
        video_labels[key] = label

    ordered_keys = sorted(video_scores)
    y_true = np.asarray([video_labels[key] for key in ordered_keys], dtype=np.int64)
    y_score = np.asarray([video_scores[key] for key in ordered_keys], dtype=np.float64)
    return binary_metrics(y_true, y_score)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    experiment = config["experiment"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    aug_cfg = config["augmentation"]

    seed = int(args.seed if args.seed is not None else experiment.get("seed", 42))
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CUDA is not available; training will run on CPU.")

    train_dataset = FFPPManifestDataset(
        manifest_csv=data_cfg["manifest"],
        split=data_cfg.get("train_split", "train"),
        compressions=data_cfg["train_compressions"],
        resolution_choices=aug_cfg.get("resolutions", [224]),
        training=True,
        horizontal_flip_prob=float(aug_cfg.get("horizontal_flip_prob", 0.5)),
    )
    # Fixed model-selection condition across every training regime.
    val_dataset = FFPPManifestDataset(
        manifest_csv=data_cfg["manifest"],
        split=data_cfg.get("val_split", "val"),
        compressions=data_cfg.get("validation_compressions", ["c23"]),
        resolution_choices=[224],
        training=False,
    )

    batch_size = int(train_cfg.get("batch_size", 16))
    num_workers = int(train_cfg.get("num_workers", 4))
    train_loader = make_loader(train_dataset, batch_size, True, num_workers, seed)
    val_loader = make_loader(val_dataset, batch_size, False, num_workers, seed)

    model = create_xception(
        num_classes=int(model_cfg.get("num_classes", 2)),
        pretrained=bool(model_cfg.get("pretrained", True)),
    ).to(device)

    weights = class_weights(train_dataset, device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    amp_enabled = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    run_dir = args.output_root / experiment["name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best.pt"
    history_path = run_dir / "history.jsonl"
    metadata_path = run_dir / "run_metadata.json"

    metadata = {
        **git_revision(),
        "config_path": str(args.config),
        "resolved_config": config,
        "experiment": experiment["name"],
        "seed": seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "manifest": str(data_cfg["manifest"]),
        "train_split": data_cfg.get("train_split", "train"),
        "val_split": data_cfg.get("val_split", "val"),
        "train_frames": len(train_dataset),
        "val_frames": len(val_dataset),
        "class_weights": weights.detach().cpu().tolist(),
        "checkpoint_selection": "video-level ROC-AUC on val c23 at 224x224",
        "preprocessing_policy": "docs/preprocessing_policy.md",
        "checkpoint_path": str(checkpoint_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    best_auc = -float("inf")
    epochs = int(train_cfg.get("epochs", 15))
    start_time = time.time()

    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            sample_count = 0

            for batch in train_loader:
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    logits = model(images)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                batch_n = int(labels.numel())
                running_loss += float(loss.detach().item()) * batch_n
                sample_count += batch_n

            train_loss = running_loss / max(sample_count, 1)
            val_metrics = evaluate_video_auc(model, val_loader, device)
            val_auc = float(val_metrics["roc_auc"])

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
            history.write(json.dumps(record) + "\n")
            history.flush()

            print(
                f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.5f} | "
                f"val_video_auc={val_auc:.5f}"
            )

            if val_auc > best_auc:
                best_auc = val_auc
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_video_auc": val_auc,
                        "seed": seed,
                        "experiment": experiment["name"],
                        "config": config,
                        "git_commit": metadata["git_commit"],
                    },
                    checkpoint_path,
                )
                print(f"  saved best checkpoint -> {checkpoint_path}")

    elapsed = time.time() - start_time
    metadata["training_time_seconds"] = elapsed
    metadata["best_val_video_auc"] = best_auc
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Training complete | best val video ROC-AUC={best_auc:.5f}")
    print(f"Run directory: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
