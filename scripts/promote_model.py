#!/usr/bin/env python
"""Train and promote the final real CAUCAFall checkpoint.

The promoted model is the one a deployment should point ``FALLGUARD_MODEL_PATH`` at.
Unlike the per-fold cross-validation checkpoints, this run trains once on the deterministic
group-disjoint split and then selects the operating threshold on the **validation** split
only. The chosen threshold is written into the metadata sidecar so serving and reporting
use the same number.

The test split is scored once, after the threshold is fixed, and recorded as evidence --
it is never used to choose the model or the threshold.

Examples
--------
    ./run.sh promote
    python scripts/promote_model.py --augment --architecture lstm
    python scripts/promote_model.py --no-augment --output models/caucafall_lstm_v2.keras
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.config import get_settings  # noqa: E402
from ai.evaluation.evaluate import compute_metrics  # noqa: E402
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.preprocessing.pose_preprocessor import PosePreprocessor  # noqa: E402
from ai.training.dataset import (  # noqa: E402
    build_windows,
    load_npy_samples,
    split_dataset,
    unique_groups,
)
from ai.training.trainer import train_model  # noqa: E402

logger = get_logger(__name__)


def threshold_grid(start: float = 0.10, stop: float = 0.95, step: float = 0.05) -> list[float]:
    values: list[float] = []
    value = start
    while value <= stop + 1e-9:
        values.append(round(value, 10))
        value += step
    return values


def sweep_threshold(
    y_true: np.ndarray, probabilities: np.ndarray
) -> tuple[float, dict[str, Any]]:
    """Return the best-F1 threshold on the supplied split."""
    best: tuple[float, dict[str, Any]] | None = None
    for threshold in threshold_grid():
        predictions = (probabilities >= threshold).astype(int)
        report = compute_metrics(y_true, predictions, threshold=threshold)
        row = {
            "threshold": float(threshold),
            "accuracy": report.accuracy,
            "precision": report.precision,
            "recall": report.recall,
            "f1": report.f1,
        }
        key = (row["f1"], row["accuracy"], row["recall"], -threshold)
        if best is None or key > (best[1]["f1"], best[1]["accuracy"],
                                  best[1]["recall"], -best[0]):
            best = (float(threshold), row)
    assert best is not None
    return best


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default="data/processed/caucafall")
    parser.add_argument("--architecture", choices=("lstm", "bilstm"), default="lstm")
    parser.add_argument("--augment", dest="augment", action="store_true", default=None)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default="models/caucafall_lstm_v2.keras")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()
    if args.quiet:
        import logging

        logging.getLogger("fallguard").setLevel(logging.WARNING)

    settings = get_settings()
    if args.sequence_length:
        settings.sequence_length = args.sequence_length
    if args.seed is not None:
        settings.random_seed = int(args.seed)
    if args.augment is not None:
        settings.augment_training = bool(args.augment)

    samples = load_npy_samples(Path(args.data).expanduser())
    if not samples:
        logger.error("No landmark files found under %s", args.data)
        return 2
    preprocessor = PosePreprocessor.from_settings(settings)
    stride = int(args.stride) if args.stride else int(max(1, settings.sequence_length // 3))
    dataset = build_windows(
        samples, preprocessor, sequence_length=settings.sequence_length, stride=stride
    )
    if len(dataset) == 0:
        logger.error("No windows produced")
        return 2
    splits = split_dataset(dataset, settings)
    print(
        f"subjects={len(unique_groups(dataset.groups))} windows={len(dataset)} "
        f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}"
    )

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = train_model(
        dataset,
        architecture=args.architecture,
        settings=settings,
        model_path=output,
        evaluate=True,
        epochs=args.epochs,
        verbose=0 if args.quiet else 1,
        samples=samples,
        preprocessor=preprocessor,
        window_stride=stride,
    )

    val = splits["val"]
    val_probabilities = np.asarray(result.model.predict(val.x, verbose=0)).reshape(-1)
    threshold, val_row = sweep_threshold(np.asarray(val.y), val_probabilities)

    test = splits["test"]
    test_probabilities = np.asarray(result.model.predict(test.x, verbose=0)).reshape(-1)
    test_report = compute_metrics(
        np.asarray(test.y), (test_probabilities >= threshold).astype(int), threshold=threshold
    )

    # Rewrite the sidecar with the validation-selected operating point.
    metadata_path = output.with_suffix(".meta.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.setdefault("serving", {})["confidence_threshold"] = float(threshold)
    metadata["serving"]["threshold_source"] = "validation_best_f1"
    metadata["validation_threshold_sweep"] = val_row
    metadata["validation"] = val_row
    metadata["test_at_validation_threshold"] = {
        "threshold": float(threshold),
        "accuracy": test_report.accuracy,
        "precision": test_report.precision,
        "recall": test_report.recall,
        "f1": test_report.f1,
        "confusion_matrix": test_report.confusion_matrix,
        "n_samples": test_report.n_samples,
    }
    metadata["promotion"] = {
        "script": "scripts/promote_model.py",
        "architecture": args.architecture,
        "augmented": bool(settings.augment_training),
        "epochs": int(args.epochs),
        "sequence_length": int(dataset.sequence_length),
        "window_stride": stride,
        "dataset": "CAUCAFall",
        "dataset_kind": "real",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("-" * 78)
    print(
        f"promoted: {output}\n"
        f"threshold: {threshold:.2f} (validation F1={val_row['f1']:.4f}, "
        f"recall={val_row['recall']:.4f})\n"
        f"test @ threshold: F1={test_report.f1:.4f} recall={test_report.recall:.4f} "
        f"precision={test_report.precision:.4f}"
    )
    print(
        "\nRecommended .env:\n"
        f"  FALLGUARD_MODEL_PATH={output}\n"
        f"  FALLGUARD_CONFIDENCE_THRESHOLD={threshold:.2f}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
