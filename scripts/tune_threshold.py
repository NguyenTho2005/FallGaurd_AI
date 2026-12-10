#!/usr/bin/env python
"""Sweep decision thresholds on the **validation split only**.

This tool exists to pick an operating point without contaminating the held-out test split.
It loads a trained checkpoint, rebuilds the deterministic group-disjoint split, evaluates
every threshold on ``val`` windows, and reports per-threshold metrics. It never touches the
test split.

Examples
--------
    python scripts/tune_threshold.py --model models/fallguard_lstm.keras --data data/processed
    python scripts/tune_threshold.py --synthetic --min-recall 0.90
    python scripts/tune_threshold.py --data data/processed --output reports/threshold_sweep.json

Outputs are prefixed ``SYNTHETIC_`` when the evaluated data is synthetic, and the script
refuses to fabricate metrics for empty or single-class validation splits.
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
from ai.evaluation.evaluate import (  # noqa: E402
    compute_metrics,
    dataset_kind_from_groups,
    is_synthetic_groups,
)
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.preprocessing.pose_preprocessor import PosePreprocessor  # noqa: E402
from ai.training.dataset import (  # noqa: E402
    WindowedDataset,
    build_windows,
    load_npy_samples,
    split_dataset,
)

logger = get_logger(__name__)


def _threshold_grid(start: float, stop: float, step: float) -> list[float]:
    if step <= 0:
        raise ValueError(f"step must be > 0, got {step}")
    if not 0.0 <= start <= 1.0 or not 0.0 <= stop <= 1.0:
        raise ValueError(f"thresholds must be within [0, 1], got start={start} stop={stop}")
    if start > stop:
        raise ValueError(f"start must be <= stop, got {start} > {stop}")
    values: list[float] = []
    current = start
    # Float stepping with rounding keeps 0.10..0.95 stable in reports.
    while current <= stop + 1e-12:
        values.append(round(min(current, stop), 10))
        current += step
    return values


def sweep_thresholds(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    thresholds: Sequence[float],
    dataset_kind: str,
) -> list[dict[str, Any]]:
    """Evaluate the same predictions across many decision thresholds."""
    y = np.asarray(y_true).reshape(-1)
    probs = np.asarray(probabilities).reshape(-1)
    if y.size == 0:
        raise ValueError("validation split is empty; refusing to sweep thresholds")
    if set(int(v) for v in np.unique(y)) != {0, 1}:
        raise ValueError(
            f"validation split must contain both classes, got {sorted(set(int(v) for v in np.unique(y)))}"
        )
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        preds = (probs >= float(threshold)).astype(int)
        report = compute_metrics(y, preds, threshold=float(threshold), dataset_kind=dataset_kind)
        cm = report.confusion_matrix
        tn, fp, fn, tp = (int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1]))
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        rows.append({
            "threshold": float(threshold),
            "accuracy": report.accuracy,
            "precision": report.precision,
            "recall": report.recall,
            "f1": report.f1,
            "fpr": fpr,
            "fnr": fnr,
            "confusion_matrix": report.confusion_matrix,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })
    return rows


def pick_best(rows: Sequence[dict[str, Any]], *, min_recall: float | None = None) -> dict[str, Any | None]:
    if not rows:
        return {"best_f1": None, "best_precision_meeting_recall": None}
    best_f1 = max(rows, key=lambda r: (r["f1"], r["recall"], -r["threshold"]))
    best_recall = None
    if min_recall is not None:
        candidates = [r for r in rows if r["recall"] >= float(min_recall)]
        if candidates:
            best_recall = max(candidates, key=lambda r: (r["precision"], r["f1"], -r["threshold"]))
    return {"best_f1": best_f1, "best_precision_meeting_recall": best_recall}


def _load_model(settings, model_path: Path):
    from ai.models.predictor import FallPredictor, ModelContractError, ModelUnavailableError

    settings.model_path = model_path
    sidecar = model_path.with_suffix(".meta.json")
    if sidecar.is_file():
        settings.model_metadata_path = sidecar
    try:
        predictor = FallPredictor(settings)
    except (ModelUnavailableError, ModelContractError) as exc:
        raise SystemExit(f"Cannot load model: {exc}") from exc
    if predictor.backend == "mock":
        raise SystemExit("Refusing to tune thresholds with the mock backend; train or supply a Keras checkpoint.")
    return predictor


def build_report(
    *,
    model_path: Path,
    data_dir: Path,
    dataset: WindowedDataset,
    val_set: WindowedDataset,
    probabilities: np.ndarray,
    rows: Sequence[dict[str, Any]],
    picks: dict[str, Any | None],
    min_recall: float | None,
) -> dict[str, Any]:
    kind = dataset_kind_from_groups(dataset.groups)
    report = {
        "model_path": str(model_path),
        "data_dir": str(data_dir),
        "split": "validation",
        "dataset_kind": kind,
        "synthetic": kind == "synthetic",
        "n_validation_windows": int(len(val_set)),
        "positive_rate": float(val_set.y.mean()) if len(val_set) else 0.0,
        "groups": sorted(str(g) for g in np.unique(val_set.groups)),
        "min_recall_target": min_recall,
        "best_f1": picks["best_f1"],
        "best_precision_meeting_recall": picks["best_precision_meeting_recall"],
        "thresholds": list(rows),
        "notes": [
            "Thresholds were evaluated on the validation split only. The test split was not touched.",
            "Selecting a threshold on the test split would leak test information into model selection.",
        ],
    }
    if kind == "synthetic":
        report["notes"].insert(
            0,
            "SYNTHETIC data: this sweep validates the tooling, not real-world fall detection.",
        )
    return report


def _render_table(rows: Sequence[dict[str, Any]]) -> str:
    header = f"{'thr':>5} {'acc':>7} {'prec':>7} {'rec':>7} {'f1':>7} {'fpr':>7} {'fnr':>7} {'tp':>4} {'fp':>4} {'tn':>4} {'fn':>4}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['threshold']:5.2f} {r['accuracy']:7.4f} {r['precision']:7.4f} {r['recall']:7.4f} "
            f"{r['f1']:7.4f} {r['fpr']:7.4f} {r['fnr']:7.4f} {r['tp']:4d} {r['fp']:4d} {r['tn']:4d} {r['fn']:4d}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="Keras checkpoint (.keras)")
    parser.add_argument("--data", default=None, help="Directory of .npy landmark files")
    parser.add_argument("--synthetic", action="store_true", help="Use data/processed/synthetic")
    parser.add_argument("--start", type=float, default=0.10)
    parser.add_argument("--stop", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--min-recall", type=float, default=None,
                        help="Also report the highest-precision threshold meeting this recall")
    parser.add_argument("--output", default=None, help="Write JSON report to this path")
    args = parser.parse_args(argv)
    configure_logging()

    model_path = Path(args.model) if args.model else Path(settings.model_path)
    if args.synthetic:
        data_dir = Path(settings.processed_dir) / "synthetic"
    else:
        data_dir = Path(args.data) if args.data else Path(settings.processed_dir)

    predictor = _load_model(settings, model_path)
    preprocessor = PosePreprocessor.from_settings(settings)
    samples = load_npy_samples(data_dir)
    if not samples:
        logger.error("No landmark files found under %s", data_dir)
        return 1
    dataset = build_windows(samples, preprocessor, sequence_length=predictor.sequence_length)
    splits = split_dataset(dataset, settings)
    val_set = splits["val"]

    if len(val_set) == 0:
        logger.error("Validation split is empty; refusing to tune thresholds on no data.")
        return 2
    present = set(int(v) for v in np.unique(val_set.y))
    if present != {0, 1}:
        logger.error("Validation split is single-class %s; refusing to fabricate threshold metrics.", sorted(present))
        return 2

    probabilities = np.asarray(predictor.model.predict(val_set.x, verbose=0)).reshape(-1)
    thresholds = _threshold_grid(args.start, args.stop, args.step)
    kind = dataset_kind_from_groups(dataset.groups)
    rows = sweep_thresholds(val_set.y, probabilities, thresholds=thresholds, dataset_kind=kind)
    picks = pick_best(rows, min_recall=args.min_recall)
    report = build_report(
        model_path=model_path, data_dir=data_dir, dataset=dataset, val_set=val_set,
        probabilities=probabilities, rows=rows, picks=picks, min_recall=args.min_recall,
    )

    if report["synthetic"]:
        print("=" * 78)
        print("  SYNTHETIC DATA -- threshold sweep validates tooling, not real performance.")
        print("=" * 78)
    print(_render_table(rows))
    print("-" * 78)
    best_f1 = picks["best_f1"]
    if best_f1:
        print(f"best F1        : thr={best_f1['threshold']:.2f} f1={best_f1['f1']:.4f} "
              f"prec={best_f1['precision']:.4f} rec={best_f1['recall']:.4f}")
    best_rec = picks["best_precision_meeting_recall"]
    if args.min_recall is not None:
        if best_rec:
            print(f"best prec@rec>={args.min_recall:.2f}: thr={best_rec['threshold']:.2f} "
                  f"prec={best_rec['precision']:.4f} rec={best_rec['recall']:.4f} f1={best_rec['f1']:.4f}")
        else:
            print(f"best prec@rec>={args.min_recall:.2f}: none met the recall target")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report         : {out}")
    else:
        default_dir = Path(settings.reports_dir)
        default_dir.mkdir(parents=True, exist_ok=True)
        stem = "SYNTHETIC_threshold_sweep" if report["synthetic"] else "threshold_sweep"
        out = default_dir / f"{stem}.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report         : {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
