#!/usr/bin/env python
"""A/B benchmark for the optional low-light enhancer on real CAUCAFall clips.

What it measures
----------------
For every frame of the selected clips, the same decoded BGR frame is passed to two
independent :class:`~ai.pose.pose_estimator.PoseEstimator` instances:

* **OFF** -- the production default, no enhancement;
* **ON**  -- the same estimator with ``low_light_enhancement=True``.

Because both estimators use the project's own MediaPipe wrapper, the comparison isolates
the enhancer: same frames, same model asset, same timestamps. Reported per clip and per
subject:

* pose-detection rate (the metric the dark-room clips fail on);
* mean frame luminance and the share of frames the enhancer actually touched;
* pose latency mean / p95 for OFF and ON, and the ON-OFF delta.

The script writes ``reports/lowlight_ab.json`` and prints a verdict. It never modifies
``data/processed/caucafall``.

Examples
--------
    ./run.sh lowlight-ab
    python scripts/ab_low_light.py --subjects 6,8 --well-lit 1
    python scripts/ab_low_light.py --max-frames 120      # quick smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.config import get_settings  # noqa: E402
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.pose.low_light import mean_luminance  # noqa: E402
from ai.pose.pose_estimator import PoseEstimator  # noqa: E402
from ai.sources.video_source import VideoFileSource  # noqa: E402

logger = get_logger(__name__)

#: Per-subject lighting, from the dataset's own ``Dataset details.xlsx``.
LIGHTING = {
    1: "210 lux natural",
    2: "203 lux natural",
    3: "218 lux natural",
    4: "221 lux natural",
    5: "127 lux artificial",
    6: "0 lux (dark)",
    7: "125 lux artificial",
    8: "0 lux (dark)",
    9: "128 lux artificial",
    10: "130 lux artificial",
}


def _percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile (``ceil(fraction * n) - 1``)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return float(ordered[index])


def discover_clips(root: Path, subjects: Iterable[int]) -> list[tuple[int, Path]]:
    clips: list[tuple[int, Path]] = []
    for subject in subjects:
        directory = root / f"Subject {subject}"
        if not directory.is_dir():
            logger.warning("Subject directory missing: %s", directory)
            continue
        for video in sorted(directory.rglob("*.avi")):
            clips.append((subject, video))
    return clips


def benchmark_clip(
    subject: int,
    video: Path,
    *,
    off: PoseEstimator,
    on: PoseEstimator,
    settings,
    max_frames: int | None,
    threshold: float,
) -> dict[str, Any]:
    source = VideoFileSource(video, settings)
    frames = 0
    luminances: list[float] = []
    off_detected = on_detected = 0
    off_latency: list[float] = []
    on_latency: list[float] = []
    enhanced = 0
    off_before = off.frames_enhanced
    on_before = on.frames_enhanced
    try:
        while True:
            item = source.read()
            if item is None:
                break
            if max_frames is not None and frames >= max_frames:
                break
            frame = item.frame
            luminance = mean_luminance(frame)
            luminances.append(luminance)

            started = time.perf_counter()
            pose_off = off.process(frame, timestamp=item.timestamp, frame_index=item.index)
            off_latency.append((time.perf_counter() - started) * 1000.0)
            off_detected += int(pose_off is not None)

            started = time.perf_counter()
            pose_on = on.process(frame, timestamp=item.timestamp, frame_index=item.index)
            on_latency.append((time.perf_counter() - started) * 1000.0)
            on_detected += int(pose_on is not None)

            frames += 1
    finally:
        source.close()

    enhanced = (on.frames_enhanced - on_before) - (off.frames_enhanced - off_before)
    dark = [value for value in luminances if value < threshold]
    return {
        "subject": subject,
        "subject_id": f"caucafall_s{subject:02d}",
        "lighting": LIGHTING.get(subject, "unknown"),
        "video": str(video),
        "activity": video.parent.name,
        "frames": frames,
        "mean_luminance": float(np.mean(luminances)) if luminances else 0.0,
        "dark_frame_share": (len(dark) / len(luminances)) if luminances else 0.0,
        "frames_enhanced": int(max(0, enhanced)),
        "enhanced_share": (max(0, enhanced) / frames) if frames else 0.0,
        "off": {
            "detected": off_detected,
            "detection_rate": off_detected / frames if frames else 0.0,
            "latency_ms_mean": float(np.mean(off_latency)) if off_latency else 0.0,
            "latency_ms_p95": _percentile(off_latency, 0.95),
        },
        "on": {
            "detected": on_detected,
            "detection_rate": on_detected / frames if frames else 0.0,
            "latency_ms_mean": float(np.mean(on_latency)) if on_latency else 0.0,
            "latency_ms_p95": _percentile(on_latency, 0.95),
        },
        "detection_rate_delta": (on_detected - off_detected) / frames if frames else 0.0,
        "latency_ms_delta_mean": (
            (float(np.mean(on_latency)) - float(np.mean(off_latency)))
            if on_latency and off_latency else 0.0
        ),
    }


def _aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    frames = sum(row["frames"] for row in rows)
    off_detected = sum(row["off"]["detected"] for row in rows)
    on_detected = sum(row["on"]["detected"] for row in rows)
    off_latency = [row["off"]["latency_ms_mean"] for row in rows if row["frames"]]
    on_latency = [row["on"]["latency_ms_mean"] for row in rows if row["frames"]]
    return {
        "clips": len(rows),
        "frames": frames,
        "off_detection_rate": off_detected / frames if frames else 0.0,
        "on_detection_rate": on_detected / frames if frames else 0.0,
        "detection_rate_delta": (on_detected - off_detected) / frames if frames else 0.0,
        "mean_luminance": float(np.mean([row["mean_luminance"] for row in rows])) if rows else 0.0,
        "enhanced_share": (
            sum(row["frames_enhanced"] for row in rows) / frames if frames else 0.0
        ),
        "off_latency_ms_mean": float(np.mean(off_latency)) if off_latency else 0.0,
        "on_latency_ms_mean": float(np.mean(on_latency)) if on_latency else 0.0,
        "latency_ms_delta_mean": (
            float(np.mean(on_latency)) - float(np.mean(off_latency))
            if off_latency and on_latency else 0.0
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Low-light enhancement — A/B on real CAUCAFall clips",
        "",
        f"Threshold: **{report['config']['threshold']:.0f}/255** · "
        f"frames per clip cap: {report['config']['max_frames'] or 'all'}",
        "",
        "| group | clips | frames | OFF pose rate | ON pose rate | delta | "
        "mean luminance | frames enhanced | OFF ms | ON ms | delta ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["summary"].items():
        lines.append(
            f"| {name} | {row['clips']} | {row['frames']} | "
            f"{row['off_detection_rate']:.4f} | {row['on_detection_rate']:.4f} | "
            f"{row['detection_rate_delta']:+.4f} | {row['mean_luminance']:.1f} | "
            f"{100*row['enhanced_share']:.1f}% | {row['off_latency_ms_mean']:.2f} | "
            f"{row['on_latency_ms_mean']:.2f} | {row['latency_ms_delta_mean']:+.2f} |"
        )

    lines += [
        "",
        "## Per-clip detail",
        "",
        "| subject | activity | frames | luminance | OFF rate | ON rate | delta | "
        "enhanced | OFF ms | ON ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["clips"]:
        lines.append(
            f"| {row['subject_id']} | {row['activity']} | {row['frames']} | "
            f"{row['mean_luminance']:.1f} | {row['off']['detection_rate']:.4f} | "
            f"{row['on']['detection_rate']:.4f} | {row['detection_rate_delta']:+.4f} | "
            f"{100*row['enhanced_share']:.0f}% | {row['off']['latency_ms_mean']:.2f} | "
            f"{row['on']['latency_ms_mean']:.2f} |"
        )
    lines += ["", f"**Verdict.** {report['verdict']}", ""]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", default="data/raw/caucafall/extracted")
    parser.add_argument("--subjects", default="6,8", help="dark-room subjects")
    parser.add_argument("--well-lit", default="1", help="well-lit control subject(s)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output", default="reports/lowlight_ab.json")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()
    if args.quiet:
        import logging

        logging.getLogger("fallguard").setLevel(logging.WARNING)

    settings = get_settings()
    threshold = float(args.threshold if args.threshold is not None else settings.low_light_threshold)
    dark_subjects = [int(part) for part in args.subjects.split(",") if part.strip()]
    control_subjects = [int(part) for part in args.well_lit.split(",") if part.strip()]

    root = Path(args.raw_dir).expanduser()
    dark_clips = discover_clips(root, dark_subjects)
    control_clips = discover_clips(root, control_subjects)
    if not dark_clips:
        logger.error("No dark-room clips found under %s", root)
        return 2
    if not control_clips:
        logger.error("No control clips found under %s", root)
        return 2

    off_settings = settings.model_copy(update={"low_light_enhancement": False})
    on_settings = settings.model_copy(
        update={"low_light_enhancement": True, "low_light_threshold": threshold}
    )

    print(f"dark clips   : {len(dark_clips)} (subjects {dark_subjects})")
    print(f"control clips: {len(control_clips)} (subjects {control_subjects})")
    print(f"threshold    : {threshold:.0f}/255")

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with PoseEstimator(off_settings) as off, PoseEstimator(on_settings) as on:
        for subject, video in dark_clips + control_clips:
            row = benchmark_clip(
                subject, video, off=off, on=on, settings=settings,
                max_frames=args.max_frames, threshold=threshold,
            )
            rows.append(row)
            print(
                f"  {row['subject_id']} {row['activity']:<18s} "
                f"lum={row['mean_luminance']:5.1f} "
                f"off={row['off']['detection_rate']:.3f} on={row['on']['detection_rate']:.3f} "
                f"delta={row['detection_rate_delta']:+.3f} "
                f"ms {row['off']['latency_ms_mean']:.1f}->{row['on']['latency_ms_mean']:.1f}"
            )

    dark_rows = [row for row in rows if row["subject"] in set(dark_subjects)]
    control_rows = [row for row in rows if row["subject"] in set(control_subjects)]
    summary = {
        "dark_rooms": _aggregate(dark_rows),
        "well_lit_control": _aggregate(control_rows),
    }

    dark_gain = summary["dark_rooms"]["detection_rate_delta"]
    control_drop = -summary["well_lit_control"]["detection_rate_delta"]
    latency_delta = summary["dark_rooms"]["latency_ms_delta_mean"]
    if dark_gain > 0.02 and control_drop < 0.01:
        verdict = (
            f"Enhancement recovers {100*dark_gain:.1f} percentage points of pose detection on "
            f"the 0-lux clips with a {100*control_drop:.2f} pp change on the well-lit control, "
            f"at +{latency_delta:.2f} ms/frame. Worth enabling."
        )
    elif dark_gain <= 0.0:
        verdict = (
            f"Enhancement does not improve dark-room pose detection "
            f"({100*dark_gain:+.1f} pp); keep FALLGUARD_LOW_LIGHT_ENHANCEMENT=false."
        )
    else:
        verdict = (
            f"Enhancement changes dark-room detection by {100*dark_gain:+.1f} pp and the "
            f"well-lit control by {-100*control_drop:+.1f} pp at +{latency_delta:.2f} ms/frame. "
            "The gain is not clearly worth the cost; keep the default off."
        )

    report = {
        "config": {
            "threshold": threshold,
            "clip_limit": settings.low_light_clip_limit,
            "gamma_max": settings.low_light_gamma_max,
            "max_frames": args.max_frames,
            "dark_subjects": dark_subjects,
            "control_subjects": control_subjects,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        },
        "summary": summary,
        "clips": rows,
        "verdict": verdict,
        "notes": [
            "Both estimators use the same MediaPipe asset and the same decoded frames; the "
            "only difference is the enhancer.",
            "ON latency includes the enhancement, so the delta is the real per-frame cost.",
            "CAUCAFall is ~23 FPS and the clips are short; these numbers are CPU-only.",
        ],
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = output.with_suffix(".md")
    markdown.write_text(render_markdown(report), encoding="utf-8")

    print("-" * 78)
    for name, row in summary.items():
        print(
            f"{name:18s} OFF={row['off_detection_rate']:.4f} ON={row['on_detection_rate']:.4f} "
            f"delta={row['detection_rate_delta']:+.4f} "
            f"latency={row['off_latency_ms_mean']:.2f}->{row['on_latency_ms_mean']:.2f} ms"
        )
    print(f"verdict: {verdict}")
    print(f"json: {output}")
    print(f"md  : {markdown}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
