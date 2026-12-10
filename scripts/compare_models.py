#!/usr/bin/env python
"""Train and evaluate LSTM vs BiLSTM on the same deterministic split.

The comparison uses the same ``WindowedDataset`` and the same group-disjoint split masks,
so any metric difference comes from the architecture, not from different data. It reports
parameter count, mean inference latency, and held-out test metrics.

The script refuses to fabricate metrics on empty/single-class test splits, and marks output
as ``SYNTHETIC_`` when the source data is synthetic.

Examples
--------
    python scripts/compare_models.py --synthetic --epochs 5
    python scripts/compare_models.py --data data/processed --output reports/compare.json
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
from ai.evaluation.evaluate import compute_metrics, dataset_kind_from_groups  # noqa: E402
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.preprocessing.pose_preprocessor import PosePreprocessor  # noqa: E402
from ai.training.dataset import build_windows, load_npy_samples, split_dataset  # noqa: E402
from ai.training.trainer import InsufficientDataError, train_model  # noqa: E402

logger = get_logger(__name__)


def _measure_latency(model: Any, sample: np.ndarray, *, runs: int = 20) -> dict[str, float]:
    # Warmup avoids counting graph/build overhead in the first call.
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
        "p99_ms": float(np.percentile(arr, 99)),
    }


def compare_architectures(
    dataset,
    *,
    settings,
    architectures: Sequence[str] = ("lstm", "bilstm"),
    epochs: int | None = None,
) -> dict[str, Any]:
    splits = split_dataset(dataset, settings)
    train_set, val_set, test_set = splits["train"], splits["val"], splits["test"]
    if len(test_set) == 0:
        raise ValueError("Test split is empty; refusing to compare models without a held-out test split.")
    if set(int(v) for v in np.unique(test_set.y)) != {0, 1}:
        raise ValueError("Test split is single-class; refusing to fabricate comparison metrics.")

    kind = dataset_kind_from_groups(dataset.groups)
    results: list[dict[str, Any]] = []
    for arch in architectures:
        result = train_model(
            dataset,
            architecture=arch,  # type: ignore[arg-type]
            settings=settings,
            model_path=Path(settings.models_dir) / f"_compare_{arch}.keras",
            evaluate=True,
            epochs=epochs,
            verbose=0,
        )
        model = result.model
        params = int(model.count_params())
        sample = test_set.x[:1]
        latency = _measure_latency(model, sample)
        probs = np.asarray(model.predict(test_set.x, verbose=0)).reshape(-1)
        preds = (probs >= float(settings.confidence_threshold)).astype(int)
        report = compute_metrics(test_set.y, preds, threshold=float(settings.confidence_threshold),
                                 dataset_kind=kind)
        row = {
            "architecture": arch,
            "parameters": params,
            "checkpoint": str(result.model_path) if result.model_path else None,
            "metrics": report.to_dict(),
            "latency_ms": latency,
            "split_sizes": {name: int(len(item)) for name, item in splits.items()},
        }
        results.append(row)

    # Pick winner by F1, then recall, then fewer params.
    ranked = sorted(results, key=lambda r: (r["metrics"]["f1"], r["metrics"]["recall"], -r["parameters"]), reverse=True)
    return {
        "dataset_kind": kind,
        "synthetic": kind == "synthetic",
        "sequence_length": int(dataset.sequence_length),
        "feature_dim": int(dataset.feature_dim),
        "threshold": float(settings.confidence_threshold),
        "results": results,
        "winner_by_f1": ranked[0]["architecture"] if ranked else None,
        "notes": [
            "Both architectures were trained on the same deterministic group-disjoint split.",
            "The test split was used only for this final comparison report, not for threshold selection.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = []
    title = "SYNTHETIC Model Comparison" if report.get("synthetic") else "Model Comparison"
    lines.append(f"# {title}")
    lines.append("")
    if report.get("synthetic"):
        lines.append("> SYNTHETIC data: validates the comparison tooling, not real-world performance.")
        lines.append("")
    lines.append(f"- sequence_length: {report['sequence_length']}")
    lines.append(f"- feature_dim: {report['feature_dim']}")
    lines.append(f"- threshold: {report['threshold']}")
    lines.append(f"- winner_by_f1: {report['winner_by_f1']}")
    lines.append("")
    lines.append("| architecture | params | acc | prec | rec | f1 | mean ms | p95 ms |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["results"]:
        m = row["metrics"]
        lat = row["latency_ms"]
        lines.append(
            f"| {row['architecture']} | {row['parameters']} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {lat['mean_ms']:.2f} | {lat['p95_ms']:.2f} |"
        )
    lines.append("")
    for note in report.get("notes", []):
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--data", default=None, help="Directory of .npy landmark files")
    src.add_argument("--synthetic", action="store_true", help="Use data/processed/synthetic")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs per architecture (default: 5)")
    parser.add_argument("--output", default=None, help="Output JSON path; markdown is written alongside it")
    args = parser.parse_args(argv)
    configure_logging()

    if args.synthetic:
        data_dir = Path(settings.processed_dir) / "synthetic"
    else:
        data_dir = Path(args.data) if args.data else Path(settings.processed_dir)
    samples = load_npy_samples(data_dir)
    if not samples:
        logger.error("No landmark files found under %s", data_dir)
        return 1
    preprocessor = PosePreprocessor.from_settings(settings)
    dataset = build_windows(samples, preprocessor, sequence_length=settings.sequence_length)
    if len(dataset) == 0:
        logger.error("No windows produced from %s", data_dir)
        return 1

    try:
        report = compare_architectures(dataset, settings=settings, epochs=args.epochs)
    except (ValueError, InsufficientDataError) as exc:
        logger.error("%s", exc)
        return 2

    reports_dir = Path(settings.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = "SYNTHETIC_model_comparison" if report["synthetic"] else "model_comparison"
    json_path = Path(args.output) if args.output else reports_dir / f"{stem}.json"
    md_path = json_path.with_suffix(".md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(render_markdown(report))
    print(f"json: {json_path}")
    print(f"md:   {md_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
