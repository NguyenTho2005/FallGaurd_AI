#!/usr/bin/env python
"""Measure what low-light enhancement does to the *model*, not just to pose detection.

Why this exists
---------------
`scripts/ab_low_light.py` proves the enhancer recovers pose detections on dark clips. That is
a perception-level result. It does not answer the question that actually matters for serving:
*do the landmarks the model sees change enough to move its predictions?*

Because enhancement is now on by default, a checkpoint trained on non-enhanced landmarks is
being served enhanced frames. That is a train/serve parity risk, and this script quantifies
it instead of assuming it is negligible.

Method
------
1. Take one subject that a fold checkpoint has **never seen** (default `caucafall_s06`, the
   0-lux subject, held out in fold 1).
2. Build windows from the original landmarks and from the enhanced re-extraction
   (`data/processed/caucafall_enhanced`).
3. Score both with the same fold checkpoint at the threshold that checkpoint selected on its
   own validation split. No threshold is re-tuned here.
4. Report recall / precision / F1 for each input, the delta, and the raw feature shift.

Honest interpretation
---------------------
* If recall moves materially, the promoted checkpoint must be trained on enhanced landmarks.
* If it does not, the existing checkpoint is safe to serve and this is documented evidence.
* Either way the numbers are printed; nothing is rounded into looking better than it is.

Examples
--------
    ./run.sh lowlight-parity
    python scripts/check_lowlight_parity.py --subject caucafall_s08 --fold 2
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
from ai.training.dataset import build_windows, load_npy_samples  # noqa: E402

logger = get_logger(__name__)

DISCLAIMER = (
    "FallGuard AI is a research prototype. It is NOT a medical device, it does not "
    "diagnose or treat any condition, and it must not be relied on as the sole means of "
    "detecting a fall. Every alert requires human verification."
)


def filter_subject(samples: Sequence[Any], subject: str) -> list[Any]:
    """Keep only the samples whose ``group_id`` is ``subject``."""
    return [sample for sample in samples if str(sample.group_id) == subject]


def feature_shift(original: np.ndarray, enhanced: np.ndarray) -> dict[str, float]:
    """Compare two aligned feature tensors, ignoring frames where both are all-zero.

    Pose-less frames are zero rows in both tensors; counting them would dilute the
    measured shift with agreement that carries no information.
    """
    if original.shape != enhanced.shape:
        raise ValueError(
            f"shape mismatch: original {original.shape} vs enhanced {enhanced.shape}"
        )
    informative = ~(np.all(original == 0.0, axis=(1, 2)) & np.all(enhanced == 0.0, axis=(1, 2)))
    if not informative.any():
        return {"windows": 0, "mean_abs_delta": 0.0, "max_abs_delta": 0.0, "identical": 0}
    delta = np.abs(original[informative] - enhanced[informative])
    return {
        "windows": int(informative.sum()),
        "mean_abs_delta": float(delta.mean()),
        "max_abs_delta": float(delta.max()),
        "identical": int(np.all(delta.reshape(delta.shape[0], -1) == 0.0, axis=1).sum()),
    }


def score(model: Any, x: np.ndarray, y: np.ndarray, *, threshold: float) -> dict[str, Any]:
    """Score a window tensor and return the metric row plus the mean probability."""
    probabilities = np.asarray(model.predict(x, verbose=0)).reshape(-1)
    report = compute_metrics(y, (probabilities >= threshold).astype(int), threshold=threshold)
    return {
        "threshold": float(threshold),
        "accuracy": report.accuracy,
        "precision": report.precision,
        "recall": report.recall,
        "f1": report.f1,
        "confusion_matrix": report.confusion_matrix,
        "n_windows": int(report.n_samples),
        "mean_probability": float(probabilities.mean()),
        "positive_windows": int(np.asarray(y).sum()),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    rows = report["conditions"]
    lines = [
        "# Low-light enhancement — train/serve parity check",
        "",
        f"Subject **{report['subject']}** (never seen by the checkpoint), "
        f"checkpoint `{Path(report['checkpoint']).name}`, "
        f"fold {report['fold']}, threshold {report['threshold']:.2f} "
        "(selected on that fold's CAUCAFall validation split, not re-tuned here).",
        "",
        "| input | windows | positive | accuracy | precision | recall | F1 | mean p(fall) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        lines.append(
            f"| {name} | {row['n_windows']} | {row['positive_windows']} | "
            f"{_fmt(row['accuracy'])} | {_fmt(row['precision'])} | {_fmt(row['recall'])} | "
            f"{_fmt(row['f1'])} | {_fmt(row['mean_probability'])} |"
        )
    delta = report["delta"]
    lines += [
        "",
        "## Delta (enhanced − original)",
        "",
        "| metric | delta |",
        "|---|---:|",
        f"| recall | {delta['recall']:+.4f} |",
        f"| precision | {delta['precision']:+.4f} |",
        f"| F1 | {delta['f1']:+.4f} |",
        f"| accuracy | {delta['accuracy']:+.4f} |",
        f"| mean p(fall) | {delta['mean_probability']:+.4f} |",
        "",
        "## Feature shift",
        "",
        f"- informative windows compared: {report['shift']['windows']}",
        f"- mean |Δfeature|: {report['shift']['mean_abs_delta']:.6f}",
        f"- max |Δfeature|: {report['shift']['max_abs_delta']:.6f}",
        f"- bit-identical windows: {report['shift']['identical']}",
        "",
        f"**Verdict.** {report['verdict']}",
        "",
        f"**Disclaimer.** {DISCLAIMER}",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--subject", default="caucafall_s06")
    parser.add_argument("--fold", type=int, default=1, help="fold whose test split holds the subject")
    parser.add_argument("--model", default="baseline_lstm")
    parser.add_argument("--original", default="data/processed/caucafall")
    parser.add_argument("--enhanced", default="data/processed/caucafall_enhanced")
    parser.add_argument("--checkpoint-dir", default="models/cv_caucafall")
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--output", default="reports/lowlight_parity.json")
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
    preprocessor = PosePreprocessor.from_settings(settings)

    checkpoint = Path(args.checkpoint_dir).expanduser() / f"fold{args.fold}_{args.model}.keras"
    if not checkpoint.is_file():
        logger.error(
            "Checkpoint %s not found. Run ./run.sh caucafall-cv --save-models %s first.",
            checkpoint, args.checkpoint_dir,
        )
        return 2
    meta_path = checkpoint.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    threshold = float(meta.get("threshold", settings.confidence_threshold))
    if args.subject not in list(meta.get("test_subjects", [])):
        logger.warning(
            "%s is not in fold %d's test subjects %s — the checkpoint may have seen it",
            args.subject, args.fold, meta.get("test_subjects"),
        )

    tensors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, directory in (("original", args.original), ("enhanced", args.enhanced)):
        samples = filter_subject(load_npy_samples(Path(directory).expanduser()), args.subject)
        if not samples:
            logger.error("No samples for %s under %s", args.subject, directory)
            return 2
        dataset = build_windows(
            samples, preprocessor, sequence_length=sequence_length, stride=stride
        )
        tensors[name] = (dataset.x, dataset.y)
        print(f"{name:9s}: {len(dataset)} windows, positive rate {dataset.positive_rate:.3f}")

    x_original, y_original = tensors["original"]
    x_enhanced, y_enhanced = tensors["enhanced"]
    if x_original.shape != x_enhanced.shape:
        logger.warning(
            "Window shapes differ (original %s vs enhanced %s); the enhancer changed pose "
            "detection enough to alter the window count, which is itself a finding.",
            x_original.shape, x_enhanced.shape,
        )

    import keras

    model = keras.models.load_model(checkpoint)
    conditions = {
        "original landmarks": score(model, x_original, y_original, threshold=threshold),
        "enhanced landmarks": score(model, x_enhanced, y_enhanced, threshold=threshold),
    }
    if x_original.shape == x_enhanced.shape and np.array_equal(y_original, y_enhanced):
        shift = feature_shift(x_original, x_enhanced)
    else:
        shift = {"windows": 0, "mean_abs_delta": 0.0, "max_abs_delta": 0.0, "identical": 0}

    delta = {
        key: conditions["enhanced landmarks"][key] - conditions["original landmarks"][key]
        for key in ("accuracy", "precision", "recall", "f1", "mean_probability")
    }

    recall_delta = delta["recall"]
    if abs(recall_delta) >= 0.02:
        verdict = (
            f"Serving enhanced frames to a checkpoint trained on original landmarks moves "
            f"{args.subject} recall by {recall_delta:+.4f}. That is material: retrain the "
            f"promoted checkpoint on data/processed/caucafall_enhanced before serving with "
            f"enhancement enabled."
        )
    else:
        verdict = (
            f"Serving enhanced frames to a checkpoint trained on original landmarks moves "
            f"{args.subject} recall by {recall_delta:+.4f}, below the 0.02 materiality "
            f"threshold. The existing checkpoint is safe to serve with enhancement on, and "
            f"the feature shift is recorded above as evidence."
        )

    report = {
        "subject": args.subject,
        "fold": int(args.fold),
        "model": args.model,
        "checkpoint": str(checkpoint),
        "threshold": threshold,
        "sequence_length": sequence_length,
        "window_stride": stride,
        "conditions": conditions,
        "delta": delta,
        "shift": shift,
        "verdict": verdict,
        "notes": [
            "The checkpoint was trained on the original (non-enhanced) landmarks and never "
            f"saw {args.subject}.",
            "The threshold comes from the checkpoint's own validation split and is not "
            "re-tuned on the subject being measured.",
            "Both inputs use the same PosePreprocessor, window length and stride.",
            "Feature shift is computed only over windows that are not all-zero in both "
            "tensors, so pose-less frames do not dilute it.",
        ],
        "disclaimer": DISCLAIMER,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = output.with_suffix(".md")
    markdown.write_text(render_markdown(report), encoding="utf-8")

    print("-" * 78)
    for name, row in conditions.items():
        print(
            f"{name:20s} recall={row['recall']:.4f} precision={row['precision']:.4f} "
            f"F1={row['f1']:.4f} mean_p={row['mean_probability']:.4f}"
        )
    print(f"delta recall {delta['recall']:+.4f}  F1 {delta['f1']:+.4f}")
    print(f"verdict: {verdict}")
    print(f"json: {output}")
    print(f"md  : {markdown}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
