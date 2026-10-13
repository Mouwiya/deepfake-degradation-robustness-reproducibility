from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.manifest_dataset import FFPPManifestDataset
from src.metrics.classification import aggregate_video_scores, binary_metrics, select_youden_threshold
from src.models.xception import create_xception
from src.utils.reproducibility import seed_everything, seed_worker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an FF++-trained Xception checkpoint on Celeb-DF v2.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/celebdf_v2_manifest.csv"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def make_loader(dataset, batch_size: int, num_workers: int, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


@torch.no_grad()
def infer_records(model, loader, device) -> list[dict[str, object]]:
    keys: list[str] = []
    scores: list[float] = []
    labels: list[int] = []
    model.eval()
    for batch in loader:
        logits = model(batch["image"].to(device, non_blocking=True))
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        keys.extend(list(batch["video_key"]))
        scores.extend(probs.astype(float).tolist())
        labels.extend(batch["label"].cpu().numpy().astype(int).tolist())
    video_scores = aggregate_video_scores(keys, np.asarray(scores, dtype=np.float64))
    video_labels: dict[str, int] = {}
    for key, label in zip(keys, labels, strict=True):
        if key in video_labels and video_labels[key] != label:
            raise ValueError(f"Inconsistent labels for {key}")
        video_labels[key] = label
    return [
        {"video_key": key, "label": video_labels[key], "score": video_scores[key]}
        for key in sorted(video_scores)
    ]


def arrays(records: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([int(row["label"]) for row in records], dtype=np.int64),
        np.asarray([float(row["score"]) for row in records], dtype=np.float64),
    )


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    experiment = config["experiment"]
    data_cfg = config["data"]
    train_cfg = config["training"]
    model_cfg = config["model"]
    eval_cfg = config["evaluation"]
    seed = int(args.seed if args.seed is not None else experiment.get("seed", 42))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("seed") is not None and int(checkpoint["seed"]) != seed:
        raise ValueError(f"Checkpoint seed={checkpoint['seed']} but requested seed={seed}")
    model = create_xception(num_classes=int(model_cfg.get("num_classes", 2)), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    batch_size = int(args.batch_size or train_cfg.get("batch_size", 16))
    num_workers = int(train_cfg.get("num_workers", 4))

    # Freeze a threshold selected only from the FF++ validation set.
    val_dataset = FFPPManifestDataset(
        manifest_csv=data_cfg["manifest"],
        split=data_cfg.get("val_split", "val"),
        compressions=data_cfg.get("validation_compressions", ["c23"]),
        resolution_choices=[224],
        training=False,
    )
    val_records = infer_records(model, make_loader(val_dataset, batch_size, num_workers, seed), device)
    val_true, val_score = arrays(val_records)
    decision_threshold = select_youden_threshold(val_true, val_score)

    resolutions = [int(x) for x in eval_cfg.get("resolutions", [224, 160, 112])]
    rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for resolution in resolutions:
        dataset = FFPPManifestDataset(
            manifest_csv=args.manifest,
            split="test",
            compressions=["native"],
            resolution_choices=[resolution],
            training=False,
        )
        records = infer_records(model, make_loader(dataset, batch_size, num_workers, seed), device)
        y_true, y_score = arrays(records)
        metrics = binary_metrics(y_true, y_score, threshold=decision_threshold)
        rows.append({
            "experiment": experiment["name"],
            "seed": seed,
            "dataset": "Celeb-DF-v2",
            "resolution": resolution,
            "videos": len(records),
            "decision_threshold": decision_threshold,
            **metrics,
        })
        for record in records:
            prediction_rows.append({
                "experiment": experiment["name"],
                "seed": seed,
                "dataset": "Celeb-DF-v2",
                "resolution": resolution,
                "video_key": record["video_key"],
                "label": record["label"],
                "score": record["score"],
                "decision_threshold": decision_threshold,
                "prediction": int(float(record["score"]) >= decision_threshold),
            })
        print(f"Celeb-DF v2 @ {resolution}: videos={len(records)} AUC={metrics['roc_auc']:.5f} F1={metrics['f1']:.5f}")

    output = args.output or Path("results/summaries") / experiment["name"] / f"seed_{seed}_celebdf_metrics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "experiment", "seed", "dataset", "resolution", "videos", "decision_threshold",
        "roc_auc", "average_precision", "accuracy", "f1", "precision", "recall", "eer",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    predictions = output.with_name(output.stem.replace("_metrics", "_predictions") + ".csv")
    with predictions.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "experiment", "seed", "dataset", "resolution", "video_key", "label", "score",
            "decision_threshold", "prediction",
        ])
        writer.writeheader()
        writer.writerows(prediction_rows)
    output.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Metrics written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
