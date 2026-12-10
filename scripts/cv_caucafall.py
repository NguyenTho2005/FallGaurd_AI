#!/usr/bin/env python
"""Deterministic 5-fold Leave-2-Subjects-Out cross-validation on CAUCAFall.

Why this exists
---------------
The single 6/2/2 split in ``reports/caucafall_evaluation.json`` holds out only two
subjects, and they happen to be the two best-lit ones. A per-subject table is not enough
evidence. This script evaluates every subject exactly once as a held-out test subject:

* 5 folds, 2 test subjects per fold;
* 2 validation subjects per fold (threshold selection only);
* the remaining 6 subjects train the model;
* **zero subject leakage**, asserted for every fold.

It compares a baseline LSTM against the augmented LSTM (and optionally the augmented
BiLSTM). Augmentation is applied to the training subjects only, after the fold split.

Thresholds are chosen on the validation split of each fold and applied unchanged to that
fold's test split. Nothing is tuned on test.

Examples
--------
    ./run.sh caucafall-cv
    python scripts/cv_caucafall.py --epochs 40 --models baseline_lstm,augmented_lstm
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.config import get_settings  # noqa: E402
from ai.evaluation.evaluate import compute_metrics  # noqa: E402
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.models.lstm import build_model  # noqa: E402
from ai.preprocessing.pose_preprocessor import PosePreprocessor  # noqa: E402
from ai.training.augmentation import augment_samples  # noqa: E402
from ai.training.cv import (  # noqa: E402
    aggregate_fold_metrics,
    fold_masks,
    leave_two_subjects_out_folds,
)
from ai.training.dataset import (  # noqa: E402
    WindowedDataset,
    build_windows,
    class_weights,
    load_npy_samples,
    unique_groups,
)

logger = get_logger(__name__)

DISCLAIMER = (
    "FallGuard AI is a research prototype. It is NOT a medical device, it does not "
    "diagnose or treat any condition, and it must not be relied on as the sole means of "
    "detecting a fall. Every alert requires human verification."
)

#: Lighting per CAUCAFall subject, from the dataset's own ``Dataset details.xlsx``.
#: Used only to highlight the dark-room rows in the report.
LIGHTING = {
    "caucafall_s01": "210 lux natural",
    "caucafall_s02": "203 lux natural",
    "caucafall_s03": "218 lux natural",
    "caucafall_s04": "221 lux natural",
    "caucafall_s05": "127 lux artificial",
    "caucafall_s06": "0 lux (dark)",
    "caucafall_s07": "125 lux artificial",
    "caucafall_s08": "0 lux (dark)",
    "caucafall_s09": "128 lux artificial",
    "caucafall_s10": "130 lux artificial",
}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "baseline_lstm": {"architecture": "lstm", "augment": False},
    "augmented_lstm": {"architecture": "lstm", "augment": True},
    "augmented_bilstm": {"architecture": "bilstm", "augment": True},
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def threshold_grid(start: float = 0.10, stop: float = 0.95, step: float = 0.05) -> list[float]:
    values: list[float] = []
    value = start
    while value <= stop + 1e-9:
        values.append(round(value, 10))
        value += step
    return values


def pick_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, dict[str, float]]:
    """Pick the best-F1 threshold on a **validation** split."""
    best: tuple[float, dict[str, float]] | None = None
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
        key = (row["f1"], row["recall"], -threshold)
        if best is None or key > (best[1]["f1"], best[1]["recall"], -best[0]):
            best = (float(threshold), row)
    assert best is not None
    return best


def _specificity(matrix: list[list[int]]) -> float:
    tn, fp = int(matrix[0][0]), int(matrix[0][1])
    return tn / (tn + fp) if (tn + fp) else 0.0


def _aucs(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float | None, float | None]:
    """ROC-AUC and PR-AUC, or ``None`` when a split is single-class."""
    if np.unique(y_true).size < 2:
        return None, None
    from sklearn.metrics import average_precision_score, roc_auc_score

    return float(roc_auc_score(y_true, probabilities)), float(
        average_precision_score(y_true, probabilities)
    )


def evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    report = compute_metrics(y_true, predictions, threshold=threshold)
    roc_auc, pr_auc = _aucs(y_true, probabilities)
    return {
        "threshold": float(threshold),
        "accuracy": report.accuracy,
        "precision": report.precision,
        "recall": report.recall,
        "f1": report.f1,
        "specificity": _specificity(report.confusion_matrix),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": report.confusion_matrix,
        "n_samples": report.n_samples,
    }


def per_subject_rows(
    dataset: WindowedDataset, probabilities: np.ndarray, *, threshold: float
) -> list[dict[str, Any]]:
    groups = np.asarray(dataset.groups, dtype=object)
    y_true = np.asarray(dataset.y).reshape(-1)
    predictions = (probabilities >= threshold).astype(int)
    rows: list[dict[str, Any]] = []
    for group in unique_groups(groups):
        mask = groups == group
        subject_y, subject_pred = y_true[mask], predictions[mask]
        entry: dict[str, Any] = {
            "subject": group,
            "lighting": LIGHTING.get(group, "unknown"),
            "windows": int(mask.sum()),
            "fall_windows": int(subject_y.sum()),
        }
        if np.unique(subject_y).size < 2:
            entry.update({"single_class": True, "recall": None, "precision": None, "f1": None})
        else:
            report = compute_metrics(subject_y, subject_pred, threshold=threshold)
            entry.update(
                {
                    "single_class": False,
                    "recall": report.recall,
                    "precision": report.precision,
                    "f1": report.f1,
                    "specificity": _specificity(report.confusion_matrix),
                }
            )
        rows.append(entry)
    return rows


def _augment_training_set(
    train_set: WindowedDataset,
    samples: Sequence[Any],
    preprocessor: PosePreprocessor,
    settings,
    *,
    stride: int,
) -> tuple[WindowedDataset, dict[str, Any]]:
    allowed = set(unique_groups(train_set.groups))
    train_samples = [sample for sample in samples if str(sample.group_id) in allowed]
    augmented = augment_samples(train_samples, settings=settings, seed=settings.random_seed)
    rebuilt = build_windows(
        augmented,
        preprocessor,
        sequence_length=train_set.sequence_length,
        stride=stride,
    )
    # Hard invariant: no validation/test subject may enter the augmented set.
    leaked = {str(sample.group_id) for sample in augmented} - allowed
    if leaked:
        raise AssertionError(f"augmentation leaked non-training groups: {sorted(leaked)}")
    return rebuilt, {
        "source_samples": len(train_samples),
        "augmented_samples": len(augmented),
        "train_windows_before": len(train_set),
        "train_windows_after": len(rebuilt),
    }


def train_fold_model(
    train_set: WindowedDataset,
    val_set: WindowedDataset,
    *,
    architecture: str,
    settings,
    epochs: int,
    seed: int,
) -> Any:
    import random as _random

    import tensorflow as tf
    from keras import backend as keras_backend

    keras_backend.clear_session()
    np.random.seed(seed)
    _random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:  # pragma: no cover - optional determinism
        pass

    model = build_model(
        architecture,  # type: ignore[arg-type]
        sequence_length=train_set.sequence_length,
        feature_dim=train_set.feature_dim,
        settings=settings,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=settings.early_stopping_patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]
    model.fit(
        train_set.x,
        train_set.y,
        validation_data=(val_set.x, val_set.y),
        epochs=int(epochs),
        batch_size=min(settings.batch_size, max(1, len(train_set))),
        class_weight=class_weights(train_set.y) or None,
        callbacks=callbacks,
        verbose=0,
    )
    return model


# --------------------------------------------------------------------------- #
# fold execution
# --------------------------------------------------------------------------- #
def run_fold(
    dataset: WindowedDataset,
    samples: Sequence[Any],
    preprocessor: PosePreprocessor,
    fold,
    *,
    settings,
    model_names: Sequence[str],
    epochs: int,
    stride: int,
    save_models: Path | None = None,
) -> dict[str, Any]:
    masks = fold_masks(dataset.groups, fold)
    train_set = dataset.subset(masks["train"])
    val_set = dataset.subset(masks["val"])
    test_set = dataset.subset(masks["test"])
    if min(len(train_set), len(val_set), len(test_set)) == 0:
        raise RuntimeError(f"fold {fold.index}: an empty split was produced")

    fold_result: dict[str, Any] = {
        **fold.to_dict(),
        "windows": {
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
        },
        "positive_rate": {
            "train": float(train_set.y.mean()),
            "val": float(val_set.y.mean()),
            "test": float(test_set.y.mean()),
        },
        "models": {},
    }

    for model_index, name in enumerate(model_names):
        spec = MODEL_SPECS[name]
        seed = int(settings.random_seed) + fold.index * 100 + model_index
        started = time.perf_counter()

        if spec["augment"]:
            fit_set, augmentation = _augment_training_set(
                train_set, samples, preprocessor, settings, stride=stride
            )
        else:
            fit_set, augmentation = train_set, {"applied": False}

        model = train_fold_model(
            fit_set,
            val_set,
            architecture=spec["architecture"],
            settings=settings,
            epochs=epochs,
            seed=seed,
        )
        val_probabilities = np.asarray(model.predict(val_set.x, verbose=0)).reshape(-1)
        threshold, val_row = pick_threshold(np.asarray(val_set.y), val_probabilities)
        test_probabilities = np.asarray(model.predict(test_set.x, verbose=0)).reshape(-1)
        test_metrics = evaluate_predictions(
            np.asarray(test_set.y), test_probabilities, threshold=threshold
        )
        subjects = per_subject_rows(test_set, test_probabilities, threshold=threshold)

        checkpoint: str | None = None
        if save_models is not None:
            # Keep each fold's checkpoint so the cross-dataset benchmark can score the
            # exact same models, at the exact same validation thresholds.
            save_models.mkdir(parents=True, exist_ok=True)
            destination = save_models / f"fold{fold.index}_{name}.keras"
            model.save(destination)
            metadata = {
                "fold": int(fold.index),
                "model": name,
                "architecture": spec["architecture"],
                "augmented": bool(spec["augment"]),
                "threshold": float(threshold),
                "validation": val_row,
                "test": test_metrics,
                "train_subjects": list(fold.train),
                "val_subjects": list(fold.val),
                "test_subjects": list(fold.test),
                "sequence_length": int(dataset.sequence_length),
                "feature_dim": int(dataset.feature_dim),
                "feature_spec_version": "1.0.0",
                "dataset": "CAUCAFall",
                "dataset_kind": "real",
                "augmentation": augmentation,
            }
            destination.with_suffix(".meta.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            checkpoint = str(destination)

        fold_result["models"][name] = {
            "architecture": spec["architecture"],
            "augmented": bool(spec["augment"]),
            "parameters": int(model.count_params()),
            "threshold": float(threshold),
            "validation": val_row,
            "test": test_metrics,
            "test_per_subject": subjects,
            "augmentation": augmentation,
            "checkpoint": checkpoint,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        logger.info(
            "fold %d %-16s thr=%.2f test F1=%.4f recall=%.4f (%.1fs)",
            fold.index, name, threshold, test_metrics["f1"], test_metrics["recall"],
            fold_result["models"][name]["elapsed_seconds"],
        )
        del model
        gc.collect()

    return fold_result


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# CAUCAFall — 5-fold Leave-2-Subjects-Out cross-validation",
        "",
        f"**Dataset:** {report['dataset']} v{report['dataset_version']} "
        f"(DOI {report['dataset_doi']}, {report['licence']})",
        "",
        f"**Folds:** {report['folds']} · **window:** {report['sequence_length']} frames, "
        f"stride {report['window_stride']} · **epochs:** {report['epochs']}",
        "",
        "Every subject is held out as test exactly once. Validation subjects are used only "
        "to choose the per-fold threshold; the test split is scored once afterwards.",
        "",
        "---",
        "",
        "## Aggregate across folds (mean ± std)",
        "",
        "| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, summary in report["aggregate"].items():
        def cell(key: str) -> str:
            entry = summary.get(key, {})
            if not entry or entry.get("n", 0) == 0:
                return "—"
            return f"{entry['mean']:.4f} ± {entry['std']:.4f}"

        lines.append(
            f"| {name} | {cell('accuracy')} | {cell('precision')} | {cell('recall')} | "
            f"{cell('f1')} | {cell('specificity')} | {cell('roc_auc')} | {cell('pr_auc')} |"
        )

    lines += [
        "",
        "## Per-fold results",
        "",
        "| fold | test subjects | model | thr | accuracy | precision | recall | F1 | specificity |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fold in report["folds_detail"]:
        for name, result in fold["models"].items():
            test = result["test"]
            lines.append(
                f"| {fold['fold']} | {', '.join(fold['test_subjects'])} | {name} | "
                f"{result['threshold']:.2f} | {_fmt(test['accuracy'])} | "
                f"{_fmt(test['precision'])} | {_fmt(test['recall'])} | {_fmt(test['f1'])} | "
                f"{_fmt(test['specificity'])} |"
            )

    lines += [
        "",
        "## Per-subject held-out recall (the number the aggregate hides)",
        "",
        "| fold | subject | lighting | model | windows | fall windows | recall | precision | F1 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for fold in report["folds_detail"]:
        for name, result in fold["models"].items():
            for row in result["test_per_subject"]:
                lighting = row["lighting"]
                if "0 lux" in lighting:
                    lighting = f"**{lighting}**"
                lines.append(
                    f"| {fold['fold']} | {row['subject']} | {lighting} | {name} | "
                    f"{row['windows']} | {row['fall_windows']} | {_fmt(row['recall'])} | "
                    f"{_fmt(row['precision'])} | {_fmt(row['f1'])} |"
                )

    lines += ["", "---", "", "## Honest reading", ""]
    lines.extend(f"- {note}" for note in report["notes"])
    lines += ["", f"**Disclaimer.** {DISCLAIMER}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default="data/processed/caucafall")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-folds", type=int, default=None, help="smoke-test limit")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--models", default="baseline_lstm,augmented_lstm,augmented_bilstm",
        help="comma-separated subset of " + ",".join(MODEL_SPECS),
    )
    parser.add_argument("--output", default="reports/caucafall_5fold_cv.json")
    parser.add_argument(
        "--save-models", default=None,
        help="directory for per-fold checkpoints (needed by the cross-dataset benchmark)",
    )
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

    model_names = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown = [name for name in model_names if name not in MODEL_SPECS]
    if unknown or not model_names:
        logger.error("unknown --models %s; choose from %s", unknown, sorted(MODEL_SPECS))
        return 2

    data_dir = Path(args.data).expanduser()
    samples = load_npy_samples(data_dir)
    if not samples:
        logger.error("No landmark files found under %s", data_dir)
        return 1
    preprocessor = PosePreprocessor.from_settings(settings)
    stride = int(args.stride) if args.stride else int(max(1, settings.sequence_length // 3))
    dataset = build_windows(
        samples, preprocessor, sequence_length=settings.sequence_length, stride=stride
    )
    if len(dataset) == 0:
        logger.error("No windows produced; every clip must exceed the window length.")
        return 1

    subjects = unique_groups(dataset.groups)
    folds = leave_two_subjects_out_folds(
        subjects, folds=args.folds, seed=settings.random_seed
    )
    if args.max_folds:
        folds = folds[: int(args.max_folds)]

    print("=" * 78)
    print("  CAUCAFall 5-fold Leave-2-Subjects-Out cross-validation")
    print(f"  subjects: {len(subjects)} | folds: {len(folds)} | models: {', '.join(model_names)}")
    print("=" * 78)

    started = time.perf_counter()
    fold_results = []
    for fold in folds:
        print(f"\n[fold {fold.index}] test={fold.test} val={fold.val}")
        fold_results.append(
            run_fold(
                dataset, samples, preprocessor, fold,
                settings=settings, model_names=model_names, epochs=args.epochs, stride=stride,
                save_models=Path(args.save_models).expanduser() if args.save_models else None,
            )
        )

    aggregate = {
        name: aggregate_fold_metrics(
            [fold["models"][name]["test"] for fold in fold_results],
            keys=("accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc"),
        )
        for name in model_names
    }

    report = {
        "dataset": "CAUCAFall",
        "dataset_version": 5,
        "dataset_doi": "10.17632/7w7fccy7ky.5",
        "licence": "CC BY 4.0",
        "dataset_kind": "real",
        "data_dir": str(data_dir),
        "folds": len(fold_results),
        "requested_folds": int(args.folds),
        "seed": int(settings.random_seed),
        "sequence_length": int(dataset.sequence_length),
        "window_stride": stride,
        "epochs": int(args.epochs),
        "models": model_names,
        "subjects": subjects,
        "aggregate": aggregate,
        "folds_detail": fold_results,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "notes": [
            "Every subject is held out as test exactly once; the 0-lux subjects s06 and s08 "
            "are therefore evaluated, unlike the single split where they were absent from test.",
            "Thresholds are chosen on each fold's validation split only and applied unchanged "
            "to that fold's test split. No test-tuned threshold is reported.",
            "Augmentation (mirror / jitter / dropout / speed) is applied to the training "
            "subjects only, after the fold split; validation and test are never augmented.",
            "CAUCAFall annotates 'the person is on the ground', not 'the person is falling'. "
            "These are fallen-state metrics, not lead-time metrics.",
            "mean ± std is the population standard deviation across folds (ddof=0). With five "
            "folds it describes spread, not a confidence interval.",
        ],
        "disclaimer": DISCLAIMER,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = output.with_suffix(".md")
    markdown.write_text(render_markdown(report), encoding="utf-8")

    print("\n" + "-" * 78)
    for name, summary in aggregate.items():
        print(
            f"{name:18s} F1={summary['f1']['mean']:.4f}±{summary['f1']['std']:.4f} "
            f"recall={summary['recall']['mean']:.4f}±{summary['recall']['std']:.4f} "
            f"precision={summary['precision']['mean']:.4f}±{summary['precision']['std']:.4f}"
        )
    print(f"json: {output}")
    print(f"md  : {markdown}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
