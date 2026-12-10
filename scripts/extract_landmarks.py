#!/usr/bin/env python
"""Convert videos into FallGuard AI landmark samples (.npy + JSON sidecars).

This is the production-quality ingestion bridge between a raw fall dataset (UR Fall,
UP-Fall, Le2i, or self-recorded webcam clips) and the training/evaluation scripts. It runs
MediaPipe pose extraction, writes only landmark arrays and metadata, and never stores a
single raw video frame to disk.

Manifest mode (recommended for labelled datasets)
------------------------------------------------
    python scripts/extract_landmarks.py \
        --manifest data/raw/manifest.csv \
        --output data/processed/urfall

The manifest is CSV or JSON with the columns:
    video_path, label, group_id, fall_start_frame, fall_end_frame

- ``video_path``: absolute, or relative to the manifest file (or ``--video-root``).
- ``label``: ``1``/``fall`` or ``0``/``non_fall``/``normal``/``adl``.
- ``group_id``: subject/recording identifier. Splits are group-disjoint, so put the same
  subject in the same group across all their clips.
- ``fall_start_frame`` / ``fall_end_frame``: optional decoded-frame indices for a fall
  span. Omit them for non-fall clips or when only a clip-level label exists.

Folder mode (quick ingestion)
-----------------------------
    python scripts/extract_landmarks.py \
        --videos data/raw/videos \
        --label-from-path \
        --output data/processed/myset

Output
------
For every processed clip the script writes:

    <output>/<label_name>/<group_id>.npy      shape (T, 33, 4), float32
    <output>/<label_name>/<group_id>.json     label, group_id, source, frame_labels, ...

The output is consumed directly by ``scripts/train.py --data <output>`` and
``scripts/evaluate.py --data <output>``.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.config import Settings, get_settings  # noqa: E402
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.pose.landmarks import PoseSample  # noqa: E402
from ai.pose.pose_estimator import PoseEstimator, PoseModelUnavailableError  # noqa: E402
from ai.pose.synthetic import SYNTHETIC_BANNER  # noqa: E402
from ai.training.dataset import (  # noqa: E402
    NON_FALL_TOKENS,
    VideoSpec,
    extract_samples_from_specs,
    label_for_path,
)

logger = get_logger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
_LABEL_TRUE = {"1", "fall", "fallen", "falling", "positive", "true", "yes"}
_LABEL_FALSE = {"0", "non_fall", "nonfall", "non-fall", "normal", "adl", "negative", "false", "no"}


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _coerce_label(value: object, *, context: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        label = int(value)
    else:
        text = str(value).strip().lower()
        if text in _LABEL_TRUE:
            return 1
        if text in _LABEL_FALSE:
            return 0
        raise ValueError(f"{context}: cannot interpret label {value!r}")
    if label not in (0, 1):
        raise ValueError(f"{context}: label must be 0 or 1, got {value!r}")
    return label


def _coerce_optional_int(value: object, *, field: str, context: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.lower() in {"none", "null", "na", "n/a"}:
            return None
        value = stripped
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: {field} must be an integer, got {value!r}") from exc
    if parsed < 0:
        raise ValueError(f"{context}: {field} must be >= 0, got {parsed}")
    return parsed


def _resolve_path(raw: object, *, base: Path, video_root: Path | None, context: str) -> Path:
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{context}: video_path is empty")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = (video_root or base) / path
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"{context}: video file not found: {resolved}")
    return resolved


def load_manifest(
    manifest_path: str | Path,
    *,
    video_root: str | Path | None = None,
) -> list[VideoSpec]:
    """Load a CSV or JSON manifest into :class:`VideoSpec` records.

    Supported JSON shapes: a list of objects, or ``{"samples": [...]}``.
    CSV files use a header row with the documented column names.
    """
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    root = Path(video_root).expanduser().resolve() if video_root else None
    base = path.parent

    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["samples"] if isinstance(payload, dict) and "samples" in payload else payload
        if not isinstance(rows, list):
            raise ValueError(f"{path}: JSON manifest must be a list or {{'samples': [...]}}")
    elif suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError(f"unsupported manifest format {path.suffix!r}; use .csv or .json")

    specs: list[VideoSpec] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{index}: manifest row must be an object")
        context = f"{path.name}:{index}"
        video_path = _resolve_path(
            row.get("video_path") or row.get("path") or row.get("video"),
            base=base,
            video_root=root,
            context=context,
        )
        label_raw = row.get("label")
        if label_raw is None:
            raise ValueError(f"{context}: missing required field 'label'")
        label = _coerce_label(label_raw, context=context)
        group_raw = row.get("group_id") or row.get("subject_id") or row.get("subject")
        if group_raw is None or not str(group_raw).strip():
            raise ValueError(f"{context}: missing required field 'group_id'")
        group_id = str(group_raw).strip()
        fall_start = _coerce_optional_int(
            row.get("fall_start_frame", row.get("fall_start")), field="fall_start_frame",
            context=context,
        )
        fall_end = _coerce_optional_int(
            row.get("fall_end_frame", row.get("fall_end")), field="fall_end_frame",
            context=context,
        )
        source = str(row.get("source") or video_path.name)
        specs.append(
            VideoSpec(
                path=video_path,
                label=label,
                group_id=group_id,
                fall_start_frame=fall_start,
                fall_end_frame=fall_end,
                source=source,
            )
        )
    if not specs:
        raise ValueError(f"{path}: manifest is empty")
    logger.info("Loaded %d video spec(s) from %s", len(specs), path)
    return specs


def _infer_group_id(video_path: Path, group_regex: str | None) -> str:
    if not group_regex:
        return video_path.stem
    match = re.search(group_regex, video_path.stem)
    if not match:
        raise ValueError(
            f"{video_path.name}: --group-regex {group_regex!r} did not match; provide an "
            "explicit group_id in a manifest instead"
        )
    return str(match.group(1) if match.groups() else match.group(0))


def discover_video_specs(
    videos_dir: str | Path,
    *,
    label: int | None = None,
    label_from_path: bool = False,
    group_regex: str | None = None,
) -> list[VideoSpec]:
    """Discover videos under a directory and infer labels/groups from the layout."""
    root = Path(videos_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"videos directory not found: {root}")
    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"no video files found under {root}")

    specs: list[VideoSpec] = []
    for path in paths:
        resolved_label = label
        if label_from_path or resolved_label is None:
            inferred = label_for_path(path, root)
            if inferred is not None:
                resolved_label = inferred
        if resolved_label is None:
            raise ValueError(
                f"{path}: cannot infer label; place it under a fall/non_fall directory, pass "
                "--label-from-path, or use --label"
            )
        specs.append(
            VideoSpec(
                path=path,
                label=int(resolved_label),
                group_id=_infer_group_id(path, group_regex),
                source=str(path.relative_to(root)),
            )
        )
    return specs


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #
def _slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    text = text.strip("._")
    return text or "sample"


def _label_name(label: int) -> str:
    return "fall" if int(label) == 1 else "non_fall"


def save_pose_sample(sample: PoseSample, output_root: Path) -> Path:
    """Write a sample as ``<root>/<label>/<group_id>.npy`` plus a JSON sidecar.

    Only landmark arrays and metadata are written -- never video or images.
    """
    directory = output_root / _label_name(int(sample.label))
    directory.mkdir(parents=True, exist_ok=True)
    base = directory / _slug(sample.group_id)
    npy_path = base.with_suffix(".npy")
    if npy_path.exists():
        # Never silently merge different recordings into one file: that would corrupt the
        # group identity that splitting relies on.
        suffix = _slug(Path(sample.source).stem) or "clip"
        npy_path = directory / f"{_slug(sample.group_id)}__{suffix}.npy"
        base = npy_path.with_suffix("")

    array = sample.to_array()
    np.save(npy_path, array.astype(np.float32))
    sidecar: dict[str, Any] = {
        "label": int(sample.label),
        "group_id": sample.group_id,
        "source": sample.source,
        "frames": int(array.shape[0]),
        "landmark_shape": list(array.shape),
        "synthetic": any(
            token in f"{sample.group_id} {sample.source}".lower()
            for token in ("synthetic", "demo")
        ),
    }
    if sample.frame_labels is not None:
        labels = np.asarray(sample.frame_labels, dtype=np.int64).reshape(-1)
        sidecar["frame_labels"] = [int(value) for value in labels]
        sidecar["positive_frames"] = int(labels.sum())
    if sidecar["synthetic"]:
        sidecar["note"] = SYNTHETIC_BANNER
    base.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return npy_path


def write_extraction_report(
    *,
    output_root: Path,
    specs: Sequence[VideoSpec],
    samples: Sequence[PoseSample],
    skipped: Sequence[str],
) -> Path:
    report = {
        "videos_requested": len(specs),
        "samples_written": len(samples),
        "skipped": list(skipped),
        "groups": sorted({sample.group_id for sample in samples}),
        "labels": {
            "fall": int(sum(1 for s in samples if int(s.label) == 1)),
            "non_fall": int(sum(1 for s in samples if int(s.label) == 0)),
        },
        "total_frames": int(sum(len(sample) for sample in samples)),
        "privacy": "landmark arrays only; no raw video frames were written",
    }
    path = output_root / "extraction_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="CSV or JSON manifest of labelled videos")
    source.add_argument("--videos", help="Directory containing videos to discover recursively")
    parser.add_argument("--output", required=True, help="Directory for .npy landmark samples")
    parser.add_argument("--video-root", default=None,
                        help="Base directory for relative video_path entries in a manifest")
    parser.add_argument("--label", default=None,
                        help="Folder-mode label for every discovered video (0/1/fall/non_fall)")
    parser.add_argument("--label-from-path", action="store_true",
                        help="Infer folder-mode labels from directory/file names")
    parser.add_argument("--group-regex", default=None,
                        help="Regex applied to the file stem; first capture group becomes group_id")
    parser.add_argument("--stride", type=int, default=1,
                        help="Keep every Nth decoded frame (default: 1)")
    parser.add_argument("--max-videos", type=int, default=None,
                        help="Process at most this many videos (smoke tests/debugging)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing .npy/.json outputs for the same group")
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse and validate inputs, but do not load MediaPipe or write files")
    parser.add_argument("--quiet", action="store_true", help="Reduce log noise")
    return parser


def _collect_specs(args: argparse.Namespace) -> list[VideoSpec]:
    if args.manifest:
        specs = load_manifest(args.manifest, video_root=args.video_root)
    else:
        label = None if args.label is None else _coerce_label(args.label, context="--label")
        specs = discover_video_specs(
            args.videos,
            label=label,
            label_from_path=bool(args.label_from_path),
        )
        # group regex is applied during discovery; re-create if user supplied it after.
        if args.group_regex:
            specs = [
                VideoSpec(
                    path=spec.path,
                    label=spec.label,
                    group_id=_infer_group_id(spec.path, args.group_regex),
                    fall_start_frame=spec.fall_start_frame,
                    fall_end_frame=spec.fall_end_frame,
                    source=spec.source,
                )
                for spec in specs
            ]
    if args.max_videos is not None:
        if args.max_videos < 1:
            raise ValueError("--max-videos must be >= 1")
        specs = specs[: args.max_videos]
    return specs


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    if args.quiet:
        import logging

        logging.getLogger("fallguard").setLevel(logging.WARNING)

    try:
        specs = _collect_specs(args)
    except Exception as exc:
        logger.error("Invalid extraction input: %s", exc)
        return 2

    output_root = Path(args.output).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"videos          : {len(specs)}")
    print(f"output          : {output_root}")
    print(f"stride          : {args.stride}")
    print("privacy         : landmarks only; raw video frames are never written")
    if args.dry_run:
        for spec in specs:
            print(f"  [dry-run] {spec.path.name} label={spec.label} group={spec.group_id}")
        return 0

    settings: Settings = get_settings()
    try:
        estimator = PoseEstimator(settings)
    except PoseModelUnavailableError as exc:
        logger.error("%s", exc)
        logger.error("Download the pose asset first: python scripts/download_mediapipe_model.py")
        return 2

    samples: list[PoseSample] = []
    skipped: list[str] = []
    try:
        for spec in specs:
            extracted = extract_samples_from_specs(
                [spec],
                settings=settings,
                stride=args.stride,
                estimator=estimator,
                keep_missing_frames=True,
                progress=not args.quiet,
            )
            if not extracted:
                skipped.append(f"{spec.path.name}: no usable pose frames")
                logger.warning("Skipping %s: no usable pose frames", spec.path.name)
                continue
            sample = extracted[0]
            if args.overwrite:
                existing = (output_root / _label_name(sample.label) / f"{_slug(sample.group_id)}.npy")
                if existing.exists():
                    existing.unlink()
                    existing.with_suffix(".json").unlink(missing_ok=True)
            out = save_pose_sample(sample, output_root)
            samples.append(sample)
            print(
                f"  wrote {out.relative_to(output_root)}  frames={len(sample):4d}  "
                f"label={sample.label}  group={sample.group_id}"
            )
    finally:
        estimator.close()

    report_path = write_extraction_report(
        output_root=output_root, specs=specs, samples=samples, skipped=skipped
    )
    print("-" * 78)
    print(f"samples written : {len(samples)}/{len(specs)}")
    print(f"skipped         : {len(skipped)}")
    print(f"report          : {report_path}")
    if skipped:
        for item in skipped:
            print(f"  skip: {item}")
    if not samples:
        logger.error("No samples were written.")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
