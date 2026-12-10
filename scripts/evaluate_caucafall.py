#!/usr/bin/env python
"""Evaluate real CAUCAFall checkpoints with a per-subject breakdown.

Why a separate script
---------------------
``scripts/evaluate.py`` answers "how good is this checkpoint?" for a whole held-out split.
That is not enough for a subject-disjoint benchmark: with ten subjects, an aggregate F1 can
hide total failure on two of them. This script adds what the dataset's structure demands:

* the same deterministic **group-disjoint** split the trainer used (whole subjects only);
* an explicit leakage assertion;
* metrics at three operating points — the default ``0.80``, the best-F1 threshold and a
  high-recall safety threshold, both chosen on the **validation split only**;
* a **per-subject** table with fall-window recall and non-fall-window specificity;
* a **per-subject × class** window count breakdown;
* a Markdown summary comparing LSTM against BiLSTM when both checkpoints are supplied.

It refuses to report anything when the test split is empty or single-class, and it labels
its own output ``SYNTHETIC_`` if any group id looks synthetic.

Examples
--------
    python scripts/evaluate_caucafall.py \\
        --data data/processed/caucafall \\
        --model lstm=models/caucafall_lstm.keras \\
        --model bilstm=models/caucafall_bilstm.keras \\
        --output reports/caucafall_evaluation.json

    # one model, custom operating points
    python scripts/evaluate_caucafall.py --data data/processed/caucafall \\
        --model lstm=models/caucafall_lstm.keras --thresholds 0.5,0.8,0.95
"""
from __future__ import annotations

import argparse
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
from ai.evaluation.evaluate import (  # noqa: E402
    NoSamplesError,
    compute_metrics,
    dataset_kind_from_groups,
)
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.preprocessing.pose_preprocessor import PosePreprocessor  # noqa: E402
from ai.training.dataset import (  # noqa: E402
    WindowedDataset,
    build_windows,
    load_npy_samples,
    split_dataset,
    unique_groups,
)

logger = get_logger(__name__)

#: Canonical disclaimer. It must appear in every artefact this script writes.
DISCLAIMER = (
    "FallGuard AI is a research prototype. It is NOT a medical device, it does not "
    "diagnose or treat any condition, and it must not be relied on as the sole means of "
    "detecting a fall. Every alert requires human verification."
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def parse_model_specs(values: Sequence[str]) -> list[tuple[str, Path]]:
    """Parse ``name=path`` arguments (a bare path is named after its stem)."""
    specs: list[tuple[str, Path]] = []
    for value in values:
        if "=" in value:
            name, _, raw_path = value.partition("=")
            name, raw_path = name.strip(), raw_path.strip()
        else:
            raw_path = value.strip()
            name = Path(raw_path).stem
        if not name or not raw_path:
            raise ValueError(f"cannot parse --model {value!r}; use name=path/to/model.keras")
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        specs.append((name, path))
    return specs


def load_predictor(settings, model_path: Path):
    """Load a Keras checkpoint with its own sidecar metadata."""
    from ai.models.predictor import FallPredictor

    settings.model_path = model_path
    sidecar = model_path.with_suffix(".meta.json")
    if sidecar.is_file():
        settings.model_metadata_path = sidecar
    predictor = FallPredictor(settings)
    if predictor.backend == "mock":
        raise RuntimeError(
            f"{model_path}: resolved to the mock backend; refusing to report it as a "
            "trained-model benchmark"
        )
    return predictor


def sweep_thresholds(
    y_true: np.ndarray, probabilities: np.ndarray, *, thresholds: Sequence[float],
    dataset_kind: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        preds = (probabilities >= float(threshold)).astype(int)
        report = compute_metrics(
            y_true, preds, threshold=float(threshold), dataset_kind=dataset_kind
        )
        tn, fp, fn, tp = (
            report.confusion_matrix[0][0], report.confusion_matrix[0][1],
            report.confusion_matrix[1][0], report.confusion_matrix[1][1],
        )
        rows.append({
            "threshold": float(threshold),
            "accuracy": report.accuracy,
            "precision": report.precision,
            "recall": report.recall,
            "f1": report.f1,
            "specificity": (tn / (tn + fp)) if (tn + fp) else 0.0,
            "false_positive_rate": (fp / (fp + tn)) if (fp + tn) else 0.0,
            "false_negative_rate": (fn / (fn + tp)) if (fn + tp) else 0.0,
            "confusion_matrix": report.confusion_matrix,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "n_samples": report.n_samples,
        })
    return rows


def pick_operating_points(
    rows: Sequence[dict[str, Any]], *, min_recall: float
) -> dict[str, Any]:
    """Choose best-F1 and best-precision-meeting-recall from a validation sweep."""
    best_f1 = max(rows, key=lambda r: (r["f1"], r["recall"], -r["threshold"]))
    meeting = [r for r in rows if r["recall"] >= min_recall]
    high_recall = (
        max(meeting, key=lambda r: (r["precision"], r["f1"], -r["threshold"]))
        if meeting else None
    )
    return {"best_f1": best_f1, "high_recall": high_recall}


def per_subject_metrics(
    dataset: WindowedDataset,
    probabilities: np.ndarray,
    *,
    threshold: float,
    dataset_kind: str,
) -> list[dict[str, Any]]:
    """Metrics per subject for the held-out split."""
    groups = np.asarray(dataset.groups, dtype=object)
    y = np.asarray(dataset.y).reshape(-1)
    preds = (probabilities >= float(threshold)).astype(int)
    rows: list[dict[str, Any]] = []
    for group in unique_groups(groups):
        mask = groups == group
        subject_y = y[mask]
        subject_pred = preds[mask]
        entry: dict[str, Any] = {
            "subject": group,
            "windows": int(mask.sum()),
            "fall_windows": int(subject_y.sum()),
            "non_fall_windows": int((1 - subject_y).sum()),
        }
        try:
            report = compute_metrics(
                subject_y, subject_pred, threshold=threshold, dataset_kind=dataset_kind
            )
            tn, fp, fn, tp = (
                report.confusion_matrix[0][0], report.confusion_matrix[0][1],
                report.confusion_matrix[1][0], report.confusion_matrix[1][1],
            )
            entry.update({
                "accuracy": report.accuracy,
                "precision": report.precision,
                "recall": report.recall,
                "f1": report.f1,
                "specificity": (tn / (tn + fp)) if (tn + fp) else None,
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "single_class": False,
            })
        except NoSamplesError:
            entry.update({"single_class": True, "note": "no windows for this subject"})
        rows.append(entry)
    return rows


def measure_latency(model: Any, sample: np.ndarray, *, runs: int = 20) -> dict[str, float]:
    for _ in range(min(3, runs)):
        model.predict(sample, verbose=0)
    times: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict(sample, verbose=0)
        times.append((time.perf_counter() - start) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "runs": int(runs),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def evaluate_checkpoint(
    name: str,
    model_path: Path,
    *,
    dataset: WindowedDataset,
    splits: dict[str, WindowedDataset],
    settings,
    grid: Sequence[float],
    min_recall: float,
    default_threshold: float,
    dataset_kind: str,
) -> dict[str, Any]:
    predictor = load_predictor(settings, model_path)
    model = predictor.model

    val_set, test_set = splits["val"], splits["test"]
    val_probs = np.asarray(model.predict(val_set.x, verbose=0)).reshape(-1)
    test_probs = np.asarray(model.predict(test_set.x, verbose=0)).reshape(-1)

    # Operating points come from validation only. The test split is scored afterwards.
    val_rows = sweep_thresholds(
        val_set.y, val_probs, thresholds=grid, dataset_kind=dataset_kind
    )
    picks = pick_operating_points(val_rows, min_recall=min_recall)

    test_rows = sweep_thresholds(
        test_set.y, test_probs, thresholds=grid, dataset_kind=dataset_kind
    )
    by_threshold = {round(row["threshold"], 10): row for row in test_rows}

    def row_at(threshold: float) -> dict[str, Any]:
        key = round(float(threshold), 10)
        if key in by_threshold:
            return by_threshold[key]
        return sweep_thresholds(
            test_set.y, test_probs, thresholds=[threshold], dataset_kind=dataset_kind
        )[0]

    operating_points: dict[str, Any] = {
        "default": {
            "threshold": float(default_threshold),
            "chosen_on": "project default (FALLGUARD_CONFIDENCE_THRESHOLD)",
            **row_at(default_threshold),
        },
        "best_f1_validation": {
            "threshold": picks["best_f1"]["threshold"],
            "chosen_on": "validation split, maximum F1",
            "validation": picks["best_f1"],
            **row_at(picks["best_f1"]["threshold"]),
        },
    }
    if picks["high_recall"]:
        operating_points["high_recall_validation"] = {
            "threshold": picks["high_recall"]["threshold"],
            "chosen_on": f"validation split, highest precision with recall >= {min_recall}",
            "validation": picks["high_recall"],
            **row_at(picks["high_recall"]["threshold"]),
        }

    per_subject = {
        label: per_subject_metrics(
            test_set, test_probs,
            threshold=operating_points[label]["threshold"],
            dataset_kind=dataset_kind,
        )
        for label in operating_points
    }
    # Validation per-subject rows exist to expose a subject that the aggregate hides --
    # the test split may simply not contain the hardest recording condition.
    val_per_subject = per_subject_metrics(
        val_set, val_probs, threshold=default_threshold, dataset_kind=dataset_kind
    )

    return {
        "name": name,
        "checkpoint": str(model_path),
        "parameters": int(model.count_params()),
        "latency_ms": measure_latency(model, test_set.x[:1]),
        "validation_sweep": val_rows,
        "test_sweep": test_rows,
        "test_operating_points": operating_points,
        "test_per_subject": per_subject,
        "validation_per_subject": val_per_subject,
        "validation_groups": unique_groups(val_set.groups),
        "test_groups": unique_groups(test_set.groups),
    }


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
    synthetic = report["synthetic"]
    title = "SYNTHETIC CAUCAFall Evaluation" if synthetic else "CAUCAFall Evaluation"
    lines: list[str] = [f"# {title}", ""]
    if synthetic:
        lines += ["> SYNTHETIC data: these numbers describe the tooling, not fall detection.", ""]
    lines += [
        f"**Dataset:** {report['dataset']} v{report['dataset_version']} "
        f"(DOI {report['dataset_doi']}, {report['licence']})",
        "",
        f"**Provenance:** `dataset_kind = \"{report['dataset_kind']}\"`",
        "",
        f"**Split:** {report['split']['train_subjects']} train / "
        f"{report['split']['val_subjects']} val / {report['split']['test_subjects']} test "
        "subjects (group-disjoint, whole subjects only)",
        "",
        f"**Windows:** train {report['split']['windows']['train']:,}, "
        f"val {report['split']['windows']['val']:,}, "
        f"test {report['split']['windows']['test']:,} "
        f"(sequence length {report['sequence_length']}, stride {report['window_stride']})",
        "",
        f"**Decision threshold (project default):** {report['default_threshold']}",
        "",
        "---",
        "",
        "## Held-out test results",
        "",
        "| model | params | operating point | thr | accuracy | precision | recall | F1 | specificity | TP | FP | TN | FN |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in report["results"]:
        for label, point in result["test_operating_points"].items():
            lines.append(
                f"| {result['name']} | {result['parameters']:,} | {label} | "
                f"{point['threshold']:.2f} | {_fmt(point['accuracy'])} | "
                f"{_fmt(point['precision'])} | {_fmt(point['recall'])} | "
                f"{_fmt(point['f1'])} | {_fmt(point['specificity'])} | "
                f"{point['tp']} | {point['fp']} | {point['tn']} | {point['fn']} |"
            )
    lines += ["", "### Inference latency (per window, CPU)", "",
              "| model | mean ms | p50 ms | p95 ms |", "|---|---:|---:|---:|"]
    for result in report["results"]:
        lat = result["latency_ms"]
        lines.append(
            f"| {result['name']} | {lat['mean_ms']:.2f} | {lat['p50_ms']:.2f} | "
            f"{lat['p95_ms']:.2f} |"
        )

    def subject_table(rows: list[dict[str, Any]]) -> list[str]:
        out = [
            "| subject | windows | fall | non-fall | accuracy | precision | recall | F1 | specificity | TP | FP | TN | FN |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            if row.get("single_class"):
                out.append(
                    f"| {row['subject']} | {row['windows']} | {row['fall_windows']} | "
                    f"{row['non_fall_windows']} | — | — | — | — | — | — | — | — | — |"
                )
                continue
            out.append(
                f"| {row['subject']} | {row['windows']} | {row['fall_windows']} | "
                f"{row['non_fall_windows']} | {_fmt(row['accuracy'])} | "
                f"{_fmt(row['precision'])} | {_fmt(row['recall'])} | {_fmt(row['f1'])} | "
                f"{_fmt(row['specificity'])} | {row['tp']} | {row['fp']} | "
                f"{row['tn']} | {row['fn']} |"
            )
        return out

    for result in report["results"]:
        lines += ["", "---", "", f"## Per-subject breakdown — {result['name']}", ""]
        for label, rows in result["test_per_subject"].items():
            point = result["test_operating_points"][label]
            lines += [f"### test · `{label}` (threshold {point['threshold']:.2f})", ""]
            lines += subject_table(rows)
            lines.append("")
        val_rows = result.get("validation_per_subject") or []
        if val_rows:
            lines += [
                f"### validation (threshold {report['default_threshold']:.2f})",
                "",
                "The validation subjects are the ones that were *not* used for gradient "
                "updates, and they are also the ones the operating points were chosen on. "
                "A subject that fails here but is absent from the test split is a real, "
                "unreported failure mode — read this table together with the test table.",
                "",
            ]
            lines += subject_table(val_rows)
            lines.append("")

    lines += ["---", "", "## Threshold sweeps", ""]
    for result in report["results"]:
        lines += [f"### {result['name']} — validation (selection split)", "",
                  "| thr | accuracy | precision | recall | F1 | specificity | TP | FP | TN | FN |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in result["validation_sweep"]:
            lines.append(
                f"| {row['threshold']:.2f} | {_fmt(row['accuracy'])} | {_fmt(row['precision'])} | "
                f"{_fmt(row['recall'])} | {_fmt(row['f1'])} | {_fmt(row['specificity'])} | "
                f"{row['tp']} | {row['fp']} | {row['tn']} | {row['fn']} |"
            )
        lines.append("")

    lines += ["---", "", "## How to read this", ""]
    for note in report["notes"]:
        lines.append(f"- {note}")
    lines += ["", f"**Disclaimer.** {DISCLAIMER}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default="data/processed/caucafall",
                        help="Directory of CAUCAFall .npy landmark samples")
    parser.add_argument("--model", action="append", required=True, metavar="NAME=PATH",
                        help="Checkpoint to evaluate; repeat for several models")
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None, help="Window stride in frames")
    parser.add_argument("--thresholds", default=None,
                        help="Comma-separated threshold grid (default: 0.10..0.95 step 0.05)")
    parser.add_argument("--default-threshold", type=float, default=None,
                        help="Threshold reported as the project default (default: settings)")
    parser.add_argument("--min-recall", type=float, default=0.90,
                        help="Recall floor for the high-recall operating point (default: 0.90)")
    parser.add_argument("--output", default=None,
                        help="JSON report path; Markdown is written alongside it")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()

    settings = get_settings()
    if args.sequence_length:
        settings.sequence_length = args.sequence_length
    default_threshold = (
        float(args.default_threshold) if args.default_threshold is not None
        else float(settings.confidence_threshold)
    )

    try:
        specs = parse_model_specs(args.model)
    except (ValueError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 2

    if args.thresholds:
        try:
            grid = sorted({float(part) for part in args.thresholds.split(",") if part.strip()})
        except ValueError:
            logger.error("--thresholds must be comma-separated numbers")
            return 2
        if not grid or min(grid) < 0.0 or max(grid) > 1.0:
            logger.error("--thresholds must lie within [0, 1]")
            return 2
    else:
        grid = [round(0.10 + 0.05 * index, 10) for index in range(18)]

    data_dir = Path(args.data).expanduser()
    samples = load_npy_samples(data_dir)
    if not samples:
        logger.error("No landmark files found under %s", data_dir)
        return 1

    dataset_kind = dataset_kind_from_groups(sample.group_id for sample in samples)
    synthetic = dataset_kind == "synthetic"
    preprocessor = PosePreprocessor.from_settings(settings)
    dataset = build_windows(
        samples, preprocessor, sequence_length=settings.sequence_length, stride=args.stride
    )
    if len(dataset) == 0:
        logger.error(
            "No windows produced. Every clip must exceed the %d-frame window.",
            settings.sequence_length,
        )
        return 1

    splits = split_dataset(dataset, settings)

    # Leakage assertion: whole subjects only, never a shared group id across splits.
    # ``split_dataset`` already enforces this; re-check here so the report can state it.
    group_sets = {name: set(unique_groups(item.groups)) for name, item in splits.items()}
    for left in ("train", "val", "test"):
        for right in ("train", "val", "test"):
            if left >= right:
                continue
            shared = group_sets[left] & group_sets[right]
            if shared:
                logger.error(
                    "Data leakage: %s appears in both the %s and %s splits", sorted(shared), left, right
                )
                return 2
    for name in ("train", "val", "test"):
        item = splits[name]
        if len(item) == 0:
            logger.error("The %s split is empty; refusing to report metrics.", name)
            return 2
        present = set(int(value) for value in np.unique(item.y))
        if present != {0, 1}:
            logger.error(
                "The %s split is single-class %s; precision/recall/F1 would be undefined.",
                name, sorted(present),
            )
            return 2

    if synthetic:
        print("=" * 78)
        print("  SYNTHETIC DATA -- these numbers describe the tooling, not fall detection.")
        print("=" * 78)

    results = []
    for name, path in specs:
        print(f"Evaluating {name} ({path}) ...")
        try:
            results.append(
                evaluate_checkpoint(
                    name, path,
                    dataset=dataset,
                    splits=splits,
                    settings=settings,
                    grid=grid,
                    min_recall=args.min_recall,
                    default_threshold=default_threshold,
                    dataset_kind=dataset_kind,
                )
            )
        except Exception as exc:
            logger.error("Could not evaluate %s: %s", name, exc)
            return 1

    notes = [
        "Operating points are chosen on the validation split only; the test split is "
        "scored once afterwards. Selecting a threshold on test would leak test information.",
        "The split is group-disjoint by subject, so no person appears in two splits. With "
        "ten subjects the test split holds only two people, so per-subject rows matter "
        "more than the aggregate: one failing subject is a real failure mode.",
        "Read the validation per-subject table before quoting the test aggregate. In this "
        "run the validation split contains one of the two 0-lux recordings, while the test "
        "split contains the two best-lit subjects -- so the test number is optimistic.",
        "Windows are labelled 'fall' when at least half of their frames are annotated as "
        "fall, using CAUCAFall's own per-frame YOLO class ids (0 = nofall, 1 = fall).",
        "CAUCAFall annotates 'the person is on the ground', not 'the person is falling'. "
        "These metrics therefore measure fallen-state detection, not lead time.",
        "Windows with missing poses are kept: undetected frames become zero landmark rows "
        "with visibility 0, so dropouts are visible to the model rather than hidden.",
        "Latency is measured with Keras model.predict() at batch size 1, so it includes "
        "framework call overhead and is an upper bound, not a throughput claim.",
    ]

    report = {
        "dataset": "CAUCAFall",
        "dataset_version": 5,
        "dataset_doi": "10.17632/7w7fccy7ky.5",
        "licence": "CC BY 4.0",
        "dataset_kind": dataset_kind,
        "synthetic": synthetic,
        "data_dir": str(data_dir),
        "sequence_length": int(dataset.sequence_length),
        "feature_dim": int(dataset.feature_dim),
        "window_stride": int(args.stride) if args.stride else int(max(1, dataset.sequence_length // 3)),
        "default_threshold": default_threshold,
        "min_recall": float(args.min_recall),
        "split": {
            "train_subjects": len(unique_groups(splits["train"].groups)),
            "val_subjects": len(unique_groups(splits["val"].groups)),
            "test_subjects": len(unique_groups(splits["test"].groups)),
            "groups": {
                name: unique_groups(item.groups) for name, item in splits.items()
            },
            "windows": {name: int(len(item)) for name, item in splits.items()},
            "positive_rate": {
                name: float(item.y.mean()) if len(item) else 0.0
                for name, item in splits.items()
            },
        },
        "results": results,
        "notes": notes,
        "disclaimer": DISCLAIMER,
    }

    output = Path(args.output) if args.output else (
        Path(settings.reports_dir) / "caucafall_evaluation.json"
    )
    if synthetic:
        output = output.with_name(f"SYNTHETIC_{output.name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_path = output.with_suffix(".md")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    print("-" * 78)
    for result in results:
        point = result["test_operating_points"]["default"]
        print(
            f"{result['name']:8s} params={result['parameters']:>7,} "
            f"thr={point['threshold']:.2f} acc={point['accuracy']:.4f} "
            f"prec={point['precision']:.4f} rec={point['recall']:.4f} f1={point['f1']:.4f}"
        )
    print(f"json: {output}")
    print(f"md  : {markdown_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
