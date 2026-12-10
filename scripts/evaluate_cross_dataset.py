#!/usr/bin/env python
"""Zero-shot cross-dataset evaluation: CAUCAFall checkpoints on UR Fall Detection.

Scientific contract
-------------------
* UR Fall is an **untouched external test set**. This script never trains, never tunes a
  threshold on it and never selects a model using it.
* Each checkpoint carries the threshold that was chosen on its own CAUCAFall
  **validation** split (stored in the fold's ``.meta.json``). That threshold is applied
  unchanged to UR Fall.
* Checkpoints are the per-fold models written by ``scripts/cv_caucafall.py
  --save-models``, so the cross-domain number is a mean ± std over five independently
  trained models rather than a single lucky run.

Two label policies are reported
-------------------------------
``falling_lying`` (primary)
    A UR Fall frame is positive when its raw label is ``0`` (falling) or ``1`` (lying),
    matching CAUCAFall's *fallen-state* annotation. ADL frames are always negative.
``lying_only`` (sensitivity)
    A frame is positive only when its raw label is ``1`` (lying). Reported because the
    dataset's own papers often quote the lying class only; the primary policy is kept
    consistent with CAUCAFall.

Both are computed from the ``raw_frame_labels`` stored in the sidecar, so switching
policy does not require re-extraction.

Examples
--------
    ./run.sh cross-dataset
    python scripts/evaluate_cross_dataset.py --models baseline_lstm,augmented_lstm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.config import get_settings  # noqa: E402
from ai.evaluation.evaluate import compute_metrics  # noqa: E402
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.preprocessing.pose_preprocessor import FEATURE_DIM, FEATURE_SPEC_VERSION, PosePreprocessor  # noqa: E402
from ai.training.cv import aggregate_fold_metrics  # noqa: E402
from ai.training.dataset import load_npy_samples, unique_groups  # noqa: E402

logger = get_logger(__name__)

DISCLAIMER = (
    "FallGuard AI is a research prototype. It is NOT a medical device, it does not "
    "diagnose or treat any condition, and it must not be relied on as the sole means of "
    "detecting a fall. Every alert requires human verification."
)

METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc")

POLICIES: dict[str, str] = {
    "falling_lying": "raw label in {0, 1} on fall sequences; ADL always negative",
    "lying_only": "raw label == 1 on fall sequences; ADL always negative",
}


# --------------------------------------------------------------------------- #
# sidecars and windows
# --------------------------------------------------------------------------- #
def load_raw_labels(directory: Path) -> dict[str, np.ndarray]:
    """Read ``raw_frame_labels`` from every sidecar, keyed by ``group_id``."""
    raw: dict[str, np.ndarray] = {}
    for path in sorted(directory.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        values = payload.get("raw_frame_labels")
        group = payload.get("group_id")
        if isinstance(values, list) and group:
            raw[str(group)] = np.asarray(values, dtype=np.int64)
    return raw


def load_metadata(directory: Path) -> dict[str, dict[str, Any]]:
    """Read every sidecar, keyed by ``group_id``."""
    metadata: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        group = payload.get("group_id")
        if group:
            metadata[str(group)] = payload
    return metadata


def _policy_label(raw: np.ndarray, *, is_adl: bool, policy: str) -> np.ndarray:
    if is_adl:
        return np.zeros(raw.shape[0], dtype=np.float32)
    if policy == "lying_only":
        return (raw == 1).astype(np.float32)
    if policy == "falling_lying":
        return np.isin(raw, (0, 1)).astype(np.float32)
    raise ValueError(f"unknown policy {policy!r}")


def build_windows_for_policy(
    samples: Sequence[Any],
    raw_labels: dict[str, np.ndarray],
    metadata: dict[str, dict[str, Any]],
    preprocessor: PosePreprocessor,
    *,
    sequence_length: int,
    stride: int,
    policy: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Window every sample, labelling frames under ``policy``.

    Mirrors :func:`ai.training.dataset.build_windows` exactly (same window positions and
    the same 0.5 majority rule) so the cross-domain windows are directly comparable.
    """
    from ai.pose.landmarks import FALL_LABEL_WINDOW_RATIO

    chunks: list[np.ndarray] = []
    labels: list[float] = []
    groups: list[str] = []
    sequence_rows: list[dict[str, Any]] = []
    for sample in samples:
        group = str(sample.group_id)
        sidecar = metadata.get(group, {})
        raw = raw_labels.get(group)
        if raw is None or raw.shape[0] != sample.to_array().shape[0]:
            logger.warning("No usable raw labels for %s; skipping", group)
            continue
        is_adl = str(sidecar.get("kind", "adl" if group.startswith("urfall_adl") else "fall")) == "adl"
        frame_labels = _policy_label(raw, is_adl=is_adl, policy=policy)
        features = preprocessor.transform_sequence(sample.to_array())
        total = features.shape[0]
        if total < sequence_length:
            logger.warning("%s has %d frames; shorter than the window", group, total)
            continue
        group_windows = 0
        group_positive = 0
        for start in range(0, total - sequence_length + 1, stride):
            end = start + sequence_length
            label = float(frame_labels[start:end].mean() >= FALL_LABEL_WINDOW_RATIO)
            chunks.append(features[start:end])
            labels.append(label)
            groups.append(group)
            group_windows += 1
            group_positive += int(label)
        sequence_rows.append(
            {
                "group_id": group,
                "kind": "adl" if is_adl else "fall",
                "frames": int(total),
                "windows": int(group_windows),
                "positive_windows": int(group_positive),
                "positive_frame_rate": float(frame_labels.mean()),
            }
        )
    if not chunks:
        return (
            np.zeros((0, sequence_length, preprocessor.feature_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=object),
            sequence_rows,
        )
    return (
        np.stack(chunks, axis=0).astype(np.float32),
        np.asarray(labels, dtype=np.float32),
        np.asarray(groups, dtype=object),
        sequence_rows,
    )


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #
def discover_checkpoints(
    directory: Path, models: Iterable[str], folds: int
) -> dict[str, list[tuple[int, Path, dict[str, Any]]]]:
    """Return ``{model: [(fold, checkpoint, meta), ...]}`` sorted by fold."""
    found: dict[str, list[tuple[int, Path, dict[str, Any]]]] = {}
    for name in models:
        entries: list[tuple[int, Path, dict[str, Any]]] = []
        for fold in range(folds):
            checkpoint = directory / f"fold{fold}_{name}.keras"
            if not checkpoint.is_file():
                continue
            meta_path = checkpoint.with_suffix(".meta.json")
            meta = (
                json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.is_file() else {}
            )
            entries.append((fold, checkpoint, meta))
        found[name] = sorted(entries, key=lambda item: item[0])
    return found


def load_keras_checkpoint(path: Path) -> Any:
    import keras

    return keras.models.load_model(path)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _specificity(matrix: list[list[int]]) -> float:
    tn, fp = int(matrix[0][0]), int(matrix[0][1])
    return tn / (tn + fp) if (tn + fp) else 0.0


def _aucs(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float | None, float | None]:
    if np.unique(y_true).size < 2:
        return None, None
    from sklearn.metrics import average_precision_score, roc_auc_score

    return float(roc_auc_score(y_true, probabilities)), float(
        average_precision_score(y_true, probabilities)
    )


def evaluate_windows(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    sequence_rows: Sequence[dict[str, Any]],
    *,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    report = compute_metrics(y_true, predictions, threshold=threshold)
    roc_auc, pr_auc = _aucs(y_true, probabilities)

    per_sequence: list[dict[str, Any]] = []
    predicted_positive = {
        group: bool((predictions[np.asarray(groups) == group] > 0).any())
        for group in unique_groups(groups)
    }
    for row in sequence_rows:
        group = row["group_id"]
        per_sequence.append(
            {
                **row,
                "predicted_positive": predicted_positive.get(group, False),
            }
        )

    fall_sequences = [row for row in per_sequence if row["kind"] == "fall"]
    adl_sequences = [row for row in per_sequence if row["kind"] == "adl"]
    detected = sum(1 for row in fall_sequences if row["predicted_positive"])
    false_alarms = sum(1 for row in adl_sequences if row["predicted_positive"])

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
        "n_windows": int(report.n_samples),
        "positive_windows": int(np.asarray(y_true).sum()),
        "fall_sequences": len(fall_sequences),
        "adl_sequences": len(adl_sequences),
        "fall_sequences_detected": int(detected),
        "fall_sequence_recall": (detected / len(fall_sequences)) if fall_sequences else 0.0,
        "adl_sequences_false_alarmed": int(false_alarms),
        "adl_sequence_false_alarm_rate": (
            false_alarms / len(adl_sequences) if adl_sequences else 0.0
        ),
        "per_sequence": per_sequence,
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


def _cell(entry: dict[str, Any]) -> str:
    if not entry or not entry.get("n"):
        return "—"
    return f"{entry['mean']:.4f} ± {entry['std']:.4f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# UR Fall Detection — zero-shot external evaluation",
        "",
        "**Training data:** CAUCAFall v5 (CC BY 4.0) · **External test data:** "
        "UR Fall Detection (University of Rzeszów)",
        "",
        "UR Fall was never trained on and never used to choose a threshold. Each "
        "checkpoint applies the threshold selected on its own CAUCAFall validation split.",
        "",
        "---",
        "",
        "## In-domain (CAUCAFall 5-fold) vs cross-domain (UR Fall)",
        "",
        "| model | domain | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, in_domain in report["in_domain"].items():
        for domain, summary in (
            ("CAUCAFall 5-fold", in_domain),
            ("UR Fall (falling+lying)", report["cross_domain"]["falling_lying"].get(name)),
            ("UR Fall (lying only)", report["cross_domain"]["lying_only"].get(name)),
        ):
            if summary is None:
                continue
            lines.append(
                f"| {name} | {domain} | {_cell(summary.get('accuracy', {}))} | "
                f"{_cell(summary.get('precision', {}))} | {_cell(summary.get('recall', {}))} | "
                f"{_cell(summary.get('f1', {}))} | {_cell(summary.get('specificity', {}))} | "
                f"{_cell(summary.get('roc_auc', {}))} | {_cell(summary.get('pr_auc', {}))} |"
            )

    for policy, title in (
        ("falling_lying", "Primary policy — falling + lying"),
        ("lying_only", "Sensitivity policy — lying only"),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            "| model | fold | threshold | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, result in report["cross_domain"][policy].items():
            for row in result.get("per_fold", []):
                lines.append(
                    f"| {name} | {row['fold']} | {row['threshold']:.2f} | "
                    f"{_fmt(row['accuracy'])} | {_fmt(row['precision'])} | "
                    f"{_fmt(row['recall'])} | {_fmt(row['f1'])} | {_fmt(row['specificity'])} | "
                    f"{_fmt(row['roc_auc'])} | {_fmt(row['pr_auc'])} |"
                )

        lines += [
            "",
            "### Sequence-level outcome",
            "",
            "| model | fall sequences detected | fall-sequence recall | ADL false alarms | ADL false-alarm rate |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, result in report["cross_domain"][policy].items():
            seq = result.get("sequence_level", {})
            lines.append(
                f"| {name} | {seq.get('fall_sequences_detected', 0)}/"
                f"{seq.get('fall_sequences', 0)} | {_fmt(seq.get('fall_sequence_recall'))} | "
                f"{seq.get('adl_sequences_false_alarmed', 0)}/"
                f"{seq.get('adl_sequences', 0)} | {_fmt(seq.get('adl_sequence_false_alarm_rate'))} |"
            )

    lines += ["", "---", "", "## Domain shift and honest reading", ""]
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
    parser.add_argument("--urfall-data", default="data/processed/ur_fall")
    parser.add_argument("--cv-report", default="reports/caucafall_5fold_cv.json")
    parser.add_argument("--checkpoint-dir", default="models/cv_caucafall")
    parser.add_argument(
        "--models", default="baseline_lstm,augmented_lstm,augmented_bilstm",
        help="comma-separated model names to evaluate",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--output", default="reports/urfall_external_evaluation.json")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()
    if args.quiet:
        import logging

        logging.getLogger("fallguard").setLevel(logging.WARNING)

    settings = get_settings()
    sequence_length = int(args.sequence_length or settings.sequence_length)
    stride = int(args.stride) if args.stride else int(max(1, sequence_length // 3))

    urfall_dir = Path(args.urfall_data).expanduser()
    samples = load_npy_samples(urfall_dir)
    if not samples:
        logger.error(
            "No UR Fall landmark files under %s. Run ./run.sh urfall-download and "
            "./run.sh urfall first.", urfall_dir,
        )
        return 2
    raw_labels = load_raw_labels(urfall_dir)
    metadata = load_metadata(urfall_dir)
    preprocessor = PosePreprocessor.from_settings(settings)

    model_names = [name.strip() for name in args.models.split(",") if name.strip()]
    checkpoints = discover_checkpoints(
        Path(args.checkpoint_dir).expanduser(), model_names, int(args.folds)
    )
    missing = [name for name, entries in checkpoints.items() if not entries]
    if missing:
        logger.error(
            "No fold checkpoints for %s under %s. Run: ./run.sh caucafall-cv "
            "--save-models %s",
            missing, args.checkpoint_dir, args.checkpoint_dir,
        )
        return 2

    in_domain: dict[str, Any] = {}
    cv_path = Path(args.cv_report)
    if cv_path.is_file():
        cv_report = json.loads(cv_path.read_text(encoding="utf-8"))
        in_domain = cv_report.get("aggregate", {})
    else:
        logger.warning("CV report %s not found; in-domain columns will be empty", cv_path)

    print("=" * 78)
    print("  UR Fall zero-shot external evaluation")
    print(f"  sequences: {len(unique_groups(np.asarray([s.group_id for s in samples], dtype=object)))}"
          f" | windows: {sequence_length} frames, stride {stride}")
    print("=" * 78)

    cross_domain: dict[str, dict[str, Any]] = {}
    for policy in POLICIES:
        x, y, groups, sequence_rows = build_windows_for_policy(
            samples, raw_labels, metadata, preprocessor,
            sequence_length=sequence_length, stride=stride, policy=policy,
        )
        if len(x) == 0:
            logger.error("No UR Fall windows produced for policy %s", policy)
            return 2
        policy_results: dict[str, Any] = {}
        for name in model_names:
            fold_rows: list[dict[str, Any]] = []
            fold_sequences: list[dict[str, Any]] = []
            for fold, checkpoint, meta in checkpoints[name]:
                if int(meta.get("feature_dim", FEATURE_DIM)) != FEATURE_DIM:
                    logger.error("%s: feature_dim mismatch (%s)", checkpoint, meta.get("feature_dim"))
                    return 2
                if int(meta.get("sequence_length", sequence_length)) != sequence_length:
                    logger.error(
                        "%s: sequence_length %s != %s",
                        checkpoint, meta.get("sequence_length"), sequence_length,
                    )
                    return 2
                threshold = float(meta.get("threshold", settings.confidence_threshold))
                model = load_keras_checkpoint(checkpoint)
                probabilities = np.asarray(model.predict(x, verbose=0)).reshape(-1)
                result = evaluate_windows(
                    y, probabilities, groups, sequence_rows, threshold=threshold
                )
                fold_rows.append({"fold": fold, **{k: result[k] for k in METRIC_KEYS},
                                  "threshold": threshold})
                fold_sequences.append({
                    "fall_sequences": result["fall_sequences"],
                    "adl_sequences": result["adl_sequences"],
                    "fall_sequences_detected": result["fall_sequences_detected"],
                    "adl_sequences_false_alarmed": result["adl_sequences_false_alarmed"],
                })
                logger.info(
                    "%s fold %d [%s] thr=%.2f F1=%.4f recall=%.4f spec=%.4f",
                    name, fold, policy, threshold, result["f1"], result["recall"],
                    result["specificity"],
                )
                del model
                try:
                    from keras import backend as keras_backend

                    keras_backend.clear_session()
                except Exception:  # pragma: no cover - optional cleanup
                    pass

            summary = aggregate_fold_metrics(fold_rows, METRIC_KEYS)
            seq_totals = {
                key: int(sum(row[key] for row in fold_sequences)) // max(1, len(fold_sequences))
                for key in (
                    "fall_sequences", "adl_sequences",
                    "fall_sequences_detected", "adl_sequences_false_alarmed",
                )
            }
            seq_totals["fall_sequence_recall"] = (
                seq_totals["fall_sequences_detected"] / seq_totals["fall_sequences"]
                if seq_totals["fall_sequences"] else 0.0
            )
            seq_totals["adl_sequence_false_alarm_rate"] = (
                seq_totals["adl_sequences_false_alarmed"] / seq_totals["adl_sequences"]
                if seq_totals["adl_sequences"] else 0.0
            )
            policy_results[name] = {
                **summary,
                "per_fold": fold_rows,
                "sequence_level": seq_totals,
                "checkpoints": [str(checkpoint) for _, checkpoint, _ in checkpoints[name]],
                "thresholds": [float(meta.get("threshold", settings.confidence_threshold))
                               for _, _, meta in checkpoints[name]],
            }
        cross_domain[policy] = policy_results

    notes = [
        "UR Fall was never used for training, model selection or threshold tuning. Each "
        "checkpoint applies the threshold chosen on its own CAUCAFall validation split.",
        "Primary policy: a fall-sequence frame is positive when the raw UR Fall label is 0 "
        "(falling) or 1 (lying), matching CAUCAFall's fallen-state annotation. ADL frames "
        "are always negative, including the deliberate lying-down activities.",
        "Sensitivity policy: lying-only (raw label == 1). The fall-sequence recall is "
        "expected to be lower because the short falling transition is excluded; this is "
        "reported for transparency, not selected post hoc.",
        "Frame-rate shift: CAUCAFall is ~23 FPS and UR Fall camera 0 is 30 FPS. Windows are "
        "fixed at 30 frames, so a UR Fall window spans ~1.0 s and a CAUCAFall window "
        "~1.3 s. This is a genuine domain shift and is not corrected here.",
        "Camera shift: CAUCAFall is a single fixed side view; UR Fall camera 0 is a "
        "different room, lens and mounting. Pose landmarks are normalised, but occlusion "
        "and foreshortening differ.",
        "UR Fall's ADL set contains deliberate lying-down activities. Treating them as "
        "negatives measures false alarms on hard negatives, which is the correct behaviour "
        "for an event detector.",
        "A cross-domain drop relative to CAUCAFall is expected and is the honest result. "
        "No UR Fall number was used to improve the model.",
    ]

    report = {
        "dataset": "UR Fall Detection",
        "role": "external_test_only",
        "source": "https://fenix.ur.edu.pl/~mkepski/ds/uf.html",
        "training_dataset": "CAUCAFall",
        "training_dataset_version": 5,
        "training_dataset_doi": "10.17632/7w7fccy7ky.5",
        "sequence_length": sequence_length,
        "window_stride": stride,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "feature_dim": FEATURE_DIM,
        "label_policies": POLICIES,
        "primary_policy": "falling_lying",
        "models": model_names,
        "in_domain": in_domain,
        "cross_domain": cross_domain,
        "notes": notes,
        "disclaimer": DISCLAIMER,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = output.with_suffix(".md")
    markdown.write_text(render_markdown(report), encoding="utf-8")

    print("\n" + "-" * 78)
    for name in model_names:
        primary = cross_domain["falling_lying"][name]
        lying = cross_domain["lying_only"][name]
        print(
            f"{name:18s} falling+lying F1={primary['f1']['mean']:.4f}"
            f"±{primary['f1']['std']:.4f}  lying-only F1={lying['f1']['mean']:.4f}"
            f"±{lying['f1']['std']:.4f}"
        )
    print(f"json: {output}")
    print(f"md  : {markdown}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
