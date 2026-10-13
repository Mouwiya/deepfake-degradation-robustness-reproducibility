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
from src.metrics.classification import (
    aggregate_video_scores,
    binary_metrics,
    select_youden_threshold,
)
from src.models.xception import create_xception
from src.utils.reproducibility import seed_everything, seed_worker

FAKE_MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Xception robustness on FF++.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None, help="Override config seed to match the checkpoint run.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--predictions-output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--revision-resolutions", type=int, nargs="+", default=None,
                        help="Evaluation-only held-out resolutions; requires separate output paths.")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config: {path}")
    return config


def make_loader(dataset, batch_size: int, num_workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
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
def infer_video_records(model, loader, device) -> list[dict[str, object]]:
    frame_keys: list[str] = []
    frame_scores: list[float] = []
    frame_labels: list[int] = []
    frame_manipulations: list[str] = []

    model.eval()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

        frame_keys.extend(list(batch["video_key"]))
        frame_scores.extend(probabilities.astype(float).tolist())
        frame_labels.extend(batch["label"].cpu().numpy().astype(int).tolist())
        frame_manipulations.extend(list(batch["manipulation"]))

    video_scores = aggregate_video_scores(frame_keys, np.asarray(frame_scores, dtype=np.float64))
    labels_by_key: dict[str, int] = {}
    manip_by_key: dict[str, str] = {}
    for key, label, manipulation in zip(frame_keys, frame_labels, frame_manipulations, strict=True):
        if key in labels_by_key and labels_by_key[key] != label:
            raise ValueError(f"Inconsistent labels for {key}")
        labels_by_key[key] = label
        manip_by_key[key] = manipulation

    return [
        {
            "video_key": key,
            "label": labels_by_key[key],
            "manipulation": manip_by_key[key],
            "score": video_scores[key],
        }
        for key in sorted(video_scores)
    ]


def arrays_for_records(records: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray([int(row["label"]) for row in records], dtype=np.int64)
    y_score = np.asarray([float(row["score"]) for row in records], dtype=np.float64)
    return y_true, y_score


def metrics_for_records(records: list[dict[str, object]], threshold: float) -> dict[str, float]:
    y_true, y_score = arrays_for_records(records)
    return binary_metrics(y_true, y_score, threshold=threshold)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    experiment = config["experiment"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]

    seed = int(args.seed if args.seed is not None else experiment.get("seed", 42))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_seed = checkpoint.get("seed")
    if checkpoint_seed is not None and int(checkpoint_seed) != seed:
        raise ValueError(f"Checkpoint seed={checkpoint_seed} but evaluation seed={seed}")

    model = create_xception(num_classes=int(model_cfg.get("num_classes", 2)), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    batch_size = int(args.batch_size or train_cfg.get("batch_size", 16))
    num_workers = int(train_cfg.get("num_workers", 4))
    compressions = eval_cfg.get("compressions", data_cfg.get("eval_compressions", ["c23", "c40"]))
    resolutions = [int(x) for x in eval_cfg.get("resolutions", [224, 160, 112])]
    if args.revision_resolutions is not None:
        resolutions = list(args.revision_resolutions)
        if not resolutions or any(r < 1 or r >= 224 or r in (160, 112) for r in resolutions):
            raise ValueError("Revision resolutions must be held-out integers in [1,223], excluding 112 and 160.")
        if args.output is None or args.predictions_output is None:
            raise ValueError("Revision evaluation requires explicit --output and --predictions-output.")
        revision_root = (REPO_ROOT / "results" / "revision_2026").resolve()
        paths = [args.output.resolve(), args.predictions_output.resolve(), args.output.with_suffix(".json").resolve()]
        if any(revision_root not in p.parents for p in paths):
            raise ValueError("Revision outputs must be under results/revision_2026/.")
        if len(set(paths)) != 3 or any(p.exists() for p in paths):
            raise FileExistsError("Revision output collision: choose unused paths; existing results are never overwritten.")

    # Select exactly one threshold on the fixed validation condition, then freeze it.
    val_dataset = FFPPManifestDataset(
        manifest_csv=data_cfg["manifest"],
        split=data_cfg.get("val_split", "val"),
        compressions=data_cfg.get("validation_compressions", ["c23"]),
        resolution_choices=[224],
        training=False,
    )
    val_loader = make_loader(val_dataset, batch_size, num_workers, seed)
    val_records = infer_video_records(model, val_loader, device)
    val_true, val_score = arrays_for_records(val_records)
    decision_threshold = select_youden_threshold(val_true, val_score)
    print(f"Validation decision threshold (Youden J, c23@224): {decision_threshold:.6f}")

    output = args.output or (
        Path("results/summaries") / experiment["name"] / f"seed_{seed}_ffpp_metrics.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output = args.predictions_output or output.with_name(
        output.stem.replace("_metrics", "_predictions") + ".csv"
    )

    rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for compression in compressions:
        for resolution in resolutions:
            dataset = FFPPManifestDataset(
                manifest_csv=data_cfg["manifest"],
                split=data_cfg.get("test_split", "test"),
                compressions=[compression],
                resolution_choices=[resolution],
                training=False,
            )
            loader = make_loader(dataset, batch_size, num_workers, seed)
            records = infer_video_records(model, loader, device)

            overall = metrics_for_records(records, decision_threshold)
            rows.append(
                {
                    "experiment": experiment["name"],
                    "seed": seed,
                    "compression": compression,
                    "resolution": resolution,
                    "subset": "overall",
                    "videos": len(records),
                    "decision_threshold": decision_threshold,
                    **overall,
                }
            )

            for record in records:
                prediction_rows.append(
                    {
                        "experiment": experiment["name"],
                        "seed": seed,
                        "compression": compression,
                        "resolution": resolution,
                        "video_key": record["video_key"],
                        "label": record["label"],
                        "manipulation": record["manipulation"],
                        "score": record["score"],
                        "decision_threshold": decision_threshold,
                        "prediction": int(float(record["score"]) >= decision_threshold),
                    }
                )

            for manipulation in FAKE_MANIPULATIONS:
                subset = [
                    row for row in records if row["manipulation"] in {"original", manipulation}
                ]
                labels = {int(row["label"]) for row in subset}
                if labels != {0, 1}:
                    continue
                metrics = metrics_for_records(subset, decision_threshold)
                rows.append(
                    {
                        "experiment": experiment["name"],
                        "seed": seed,
                        "compression": compression,
                        "resolution": resolution,
                        "subset": manipulation,
                        "videos": len(subset),
                        "decision_threshold": decision_threshold,
                        **metrics,
                    }
                )

            print(
                f"{compression} @ {resolution:3d} | videos={len(records):4d} | "
                f"AUC={overall['roc_auc']:.5f} | F1={overall['f1']:.5f}"
            )

    fieldnames = [
        "experiment", "seed", "compression", "resolution", "subset", "videos",
        "decision_threshold", "roc_auc", "average_precision", "accuracy", "f1",
        "precision", "recall", "eer",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    prediction_fields = [
        "experiment", "seed", "compression", "resolution", "video_key", "label",
        "manipulation", "score", "decision_threshold", "prediction",
    ]
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    with predictions_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=prediction_fields)
        writer.writeheader()
        writer.writerows(prediction_rows)

    json_output = output.with_suffix(".json")
    json_output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Metrics written:     {output}")
    print(f"Predictions written: {predictions_output}")
    print(f"JSON written:        {json_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
