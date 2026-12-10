#!/usr/bin/env python
"""Benchmark FallGuard AI FPS and per-stage latency.

The benchmark measures how long each stage of the pipeline takes on the current machine.
It can read frames from a video file or generate synthetic frames in-process. It reports
mean, p50, p95, p99 latency per stage and overall FPS.

Examples
--------
    python scripts/benchmark.py --source synthetic --frames 120 --backend mock
    python scripts/benchmark.py --source data/samples/clips/synthetic_room.avi --backend keras
    python scripts/benchmark.py --source synthetic --frames 60 --output reports/bench.json

The report always labels the model backend and the data type. Synthetic frame sources and
mock backends are never presented as real-world performance claims.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.config import Settings, get_settings  # noqa: E402
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.pose.landmarks import PoseFrame  # noqa: E402
from ai.preprocessing.pose_preprocessor import PosePreprocessor  # noqa: E402

logger = get_logger(__name__)


def _percentiles(values_ms: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(list(values_ms), dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


def _synthetic_frames(count: int, width: int = 640, height: int = 480) -> list[np.ndarray]:
    rng = np.random.default_rng(20240917)
    frames: list[np.ndarray] = []
    for _ in range(count):
        frame = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
        # Add a simple moving blob so frames aren't identical; keeps OpenCV/MediaPipe paths honest.
        margin_y = min(40, max(1, height // 4))
        margin_x = min(30, max(1, width // 4))
        low_y, high_y = margin_y, max(margin_y + 1, height - margin_y)
        low_x, high_x = margin_x, max(margin_x + 1, width - margin_x)
        y = int(rng.integers(low_y, high_y))
        x = int(rng.integers(low_x, high_x))
        frame[max(0, y - margin_y):min(height, y + margin_y),
              max(0, x - margin_x):min(width, x + margin_x)] = 180
        frames.append(frame)
    return frames


def _video_frames(path: Path, limit: int | None) -> list[np.ndarray]:
    from ai.sources.video_source import VideoFileSource

    frames: list[np.ndarray] = []
    source = VideoFileSource(path)
    try:
        while limit is None or len(frames) < limit:
            item = source.read()
            if item is None:
                break
            frames.append(item.frame)
    finally:
        source.close()
    return frames


def _load_frames(source: str, frames: int | None) -> tuple[list[np.ndarray], str]:
    if source == "synthetic":
        count = int(frames or 120)
        return _synthetic_frames(count), "synthetic"
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"source video not found: {path}")
    loaded = _video_frames(path, frames)
    kind = "synthetic" if "synthetic" in path.name.lower() else "real"
    return loaded, kind


def benchmark(
    *,
    frames: Sequence[np.ndarray],
    backend: str,
    settings: Settings,
) -> dict[str, Any]:
    from ai.inference.pipeline import FallDetectionPipeline
    from ai.models.mock_model import MockFallModel
    from ai.models.predictor import FallPredictor

    settings = Settings(**{**settings.model_dump(), "model_backend": backend})
    preprocessor = PosePreprocessor.from_settings(settings)

    pose_estimator = None
    try:
        from ai.pose.pose_estimator import PoseEstimator

        pose_estimator = PoseEstimator(settings)
    except Exception as exc:
        logger.warning("Pose estimator unavailable; pose stage will be measured as no-op: %s", exc)

    if backend == "mock":
        predictor = FallPredictor(settings, backend="mock")
    else:
        # Use real predictor; allow_missing=False so benchmark is honest.
        try:
            predictor = FallPredictor(settings)
        except Exception as exc:
            raise RuntimeError(f"Cannot load keras backend for benchmark: {exc}") from exc

    pipeline = FallDetectionPipeline(settings, pose_estimator=pose_estimator, predictor=predictor)

    stage_times: dict[str, list[float]] = {
        "pose_ms": [],
        "preprocess_ms": [],
        "inference_ms": [],
        "total_ms": [],
    }

    started = time.perf_counter()
    for index, frame in enumerate(frames):
        t0 = time.perf_counter()

        t_pose = time.perf_counter()
        pose_frame = None
        if pipeline.pose_estimator is not None and pipeline.pose_estimator.is_available:
            pose_frame = pipeline.pose_estimator.process(frame, timestamp=float(index) / 30.0, frame_index=index)
        stage_times["pose_ms"].append((time.perf_counter() - t_pose) * 1000.0)

        t_pre = time.perf_counter()
        if pose_frame is not None:
            features = preprocessor.transform(pose_frame.landmarks)
            pipeline.buffer.push(features, timestamp=float(index) / 30.0)
        else:
            pipeline.buffer.push_zeros(timestamp=float(index) / 30.0)
        stage_times["preprocess_ms"].append((time.perf_counter() - t_pre) * 1000.0)

        t_inf = time.perf_counter()
        window = pipeline.buffer.window()
        if window is not None:
            pipeline.predictor.predict_proba(window)
        stage_times["inference_ms"].append((time.perf_counter() - t_inf) * 1000.0)

        stage_times["total_ms"].append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - started

    try:
        pipeline.close()
    except Exception:
        logger.debug("Pipeline close failed during benchmark", exc_info=True)

    per_stage = {name: _percentiles(vals) for name, vals in stage_times.items()}
    fps = len(frames) / elapsed if elapsed > 0 else 0.0
    return {
        "frames": len(frames),
        "elapsed_seconds": float(elapsed),
        "fps": float(fps),
        "per_stage": per_stage,
    }


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="synthetic",
                        help="'synthetic' or path to a video file")
    parser.add_argument("--frames", type=int, default=120, help="Number of frames to benchmark")
    parser.add_argument("--backend", choices=("mock", "keras"), default="mock")
    parser.add_argument("--output", default=None, help="Write JSON report to this path")
    args = parser.parse_args(argv)
    configure_logging()

    try:
        frames, data_kind = _load_frames(args.source, args.frames)
    except Exception as exc:
        logger.error("%s", exc)
        return 2
    if not frames:
        logger.error("No frames loaded from source %s", args.source)
        return 1

    result = benchmark(frames=frames, backend=args.backend, settings=settings)
    report = {
        "benchmark": result,
        "model_backend": args.backend,
        "data_kind": data_kind,
        "source": args.source,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "notes": [],
    }
    if args.backend == "mock":
        report["notes"].append("Mock backend: kinematic heuristic, not a trained model.")
    if data_kind == "synthetic":
        report["notes"].append("Synthetic/random frames: validates plumbing, not real-camera performance.")
    report["notes"].append("Per-stage times are measured independently; total_ms is end-to-end per frame.")

    print(json.dumps({
        "fps": round(result["fps"], 2),
        "frames": result["frames"],
        "backend": args.backend,
        "data_kind": data_kind,
        "mean_total_ms": round(result["per_stage"]["total_ms"]["mean_ms"], 3),
    }, indent=2))
    for stage, stats in result["per_stage"].items():
        print(f"{stage:14s} mean={stats['mean_ms']:.3f}ms p50={stats['p50_ms']:.3f}ms "
              f"p95={stats['p95_ms']:.3f}ms p99={stats['p99_ms']:.3f}ms")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report: {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
