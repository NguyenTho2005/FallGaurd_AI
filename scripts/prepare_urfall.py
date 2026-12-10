#!/usr/bin/env python
"""Convert UR Fall Detection RGB sequences into FallGuard AI landmark samples.

Verified label semantics (inspected on the real CSVs, 2026-11-29)
----------------------------------------------------------------
The CSVs have **no header**. Each row is::

    sequence, frame, label, <8 accelerometer / sensor columns>

``label`` takes exactly three values:

* ``-1`` — not lying / no fall in progress (standing, walking, sitting, ...);
* ``0``  — the fall transition (the person is going down);
* ``1``  — lying (on the ground, or on a bed for the ADL "lie down" activities).

The ADL files are not all negative: ``adl-10``, ``adl-11``, ``adl-21``..``adl-23`` and
``adl-30``..``adl-40`` contain label ``0`` and ``1`` frames (deliberate lying-down /
getting-up activities). For an **event detector** those are hard negatives: no fall
occurred, the person chose to lie down. This ingester therefore:

* keeps the dataset's raw per-frame labels in the sidecar (``raw_frame_labels``);
* writes a binary ``frame_labels`` timeline where, for **fall** sequences, a frame is
  positive when its raw label is in ``--positive-labels`` (default ``0,1`` =
  falling+lying, matching CAUCAFall's fallen-state semantics), and for **ADL**
  sequences every frame is negative;
* records both choices in the manifest so the report can state them.

``group_id`` is ``urfall_fall_01`` … ``urfall_adl_40`` (never ``synthetic``). The
dataset is an **untouched external test set**: this script never trains or tunes.

Examples
--------
    ./run.sh urfall
    python scripts/prepare_urfall.py --dry-run
    python scripts/prepare_urfall.py --positive-labels 1     # lying-only variant
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.config import Settings, get_settings  # noqa: E402
from ai.logging_config import configure_logging, get_logger  # noqa: E402
from ai.pose.landmarks import PoseFrame, PoseSample  # noqa: E402
from ai.pose.pose_estimator import PoseEstimator, PoseModelUnavailableError  # noqa: E402

logger = get_logger(__name__)

VALID_LABELS = frozenset({-1, 0, 1})
_VIDEO_PATTERN = re.compile(r"^(?P<sequence>(?:fall|adl)-\d{2})-cam0\.mp4$", re.IGNORECASE)
_SENSOR_COLUMNS = 8


class UrFallSchemaError(RuntimeError):
    """Raised when a UR Fall CSV does not match the verified schema."""


# --------------------------------------------------------------------------- #
# annotation parsing
# --------------------------------------------------------------------------- #
def parse_annotation_csv(path: str | Path) -> dict[str, dict[int, int]]:
    """Parse one UR Fall CSV into ``{sequence: {frame_ordinal: raw_label}}``.

    The file has no header. The first three fields must be ``sequence``, a 1-based frame
    ordinal and a label in ``{-1, 0, 1}``; the remaining sensor columns are validated as
    floats but not used.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"annotation CSV not found: {path}")
    annotations: dict[str, dict[int, int]] = {}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        for line_number, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) < 3 + _SENSOR_COLUMNS:
                raise UrFallSchemaError(
                    f"{path}:{line_number}: expected at least {3 + _SENSOR_COLUMNS} "
                    f"columns, got {len(row)}"
                )
            sequence = row[0].strip()
            try:
                frame = int(row[1])
                label = int(row[2])
                for value in row[3:3 + _SENSOR_COLUMNS]:
                    float(value)
            except ValueError as exc:
                raise UrFallSchemaError(
                    f"{path}:{line_number}: non-numeric field in {row[:4]!r}"
                ) from exc
            if not sequence:
                raise UrFallSchemaError(f"{path}:{line_number}: empty sequence name")
            if frame < 1:
                raise UrFallSchemaError(f"{path}:{line_number}: frame must be >= 1, got {frame}")
            if label not in VALID_LABELS:
                raise UrFallSchemaError(
                    f"{path}:{line_number}: label must be -1, 0 or 1, got {label}"
                )
            annotations.setdefault(sequence, {})[frame] = label
    if not annotations:
        raise UrFallSchemaError(f"{path}: no annotation rows found")
    return annotations


def load_annotations(raw_dir: str | Path) -> dict[str, dict[int, int]]:
    """Merge the falls and ADL CSVs into one ``sequence -> frame -> label`` map."""
    root = Path(raw_dir)
    merged: dict[str, dict[int, int]] = {}
    for name in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv"):
        path = root / name
        if not path.is_file():
            logger.warning("Annotation CSV missing: %s", path)
            continue
        for sequence, frames in parse_annotation_csv(path).items():
            if sequence in merged:
                raise UrFallSchemaError(f"{sequence} appears in more than one CSV")
            merged[sequence] = frames
    if not merged:
        raise UrFallSchemaError(f"no UR Fall annotation CSVs found under {root}")
    return merged


def is_adl_sequence(sequence: str) -> bool:
    return sequence.lower().startswith("adl-")


def group_id_for(sequence: str) -> str:
    """``fall-01`` -> ``urfall_fall_01``; ``adl-40`` -> ``urfall_adl_40``."""
    return f"urfall_{sequence.replace('-', '_')}"


def align_frame_labels(
    annotations: dict[int, int],
    frame_count: int,
    *,
    positive_labels: Iterable[int],
    is_adl: bool,
    context: str = "",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Project sparse raw labels onto ``frame_count`` decoded frames.

    Rules (same alignment rule as the CAUCAFall ingester):

    * decoded frame ``i`` takes the annotation for ordinal ``i + 1``;
    * unannotated frames carry the previous label forward (annotators stop writing at
      the end of some clips);
    * frames before the first annotation default to ``-1`` (not lying / unknown);
    * for ADL sequences the binary label is always ``0`` regardless of the raw label,
      because deliberate lying-down is a hard negative for an event detector.
    """
    if frame_count <= 0:
        raise ValueError(f"{context}: frame_count must be positive, got {frame_count}")
    positives = {int(value) for value in positive_labels}
    raw = np.full(frame_count, -1, dtype=np.int64)
    binary = np.zeros(frame_count, dtype=np.int64)
    last = -1
    exact = carried = 0
    lowest = min(annotations)
    highest = max(annotations)
    for index in range(frame_count):
        ordinal = index + 1
        if ordinal in annotations:
            last = int(annotations[ordinal])
            exact += 1
        elif lowest <= ordinal <= highest:
            carried += 1
        raw[index] = last
        binary[index] = 0 if is_adl else int(last in positives)
    stats = {
        "frames": frame_count,
        "annotated_frames_used": exact,
        "carried_forward_frames": carried,
        "raw_label_counts": {
            str(value): int((raw == value).sum()) for value in sorted(VALID_LABELS)
        },
        "binary_positive_frames": int(binary.sum()),
        "binary_positive_rate": float(binary.mean()),
        "positive_labels": sorted(positives),
        "adl_forced_negative": bool(is_adl),
        "first_annotation_ordinal": lowest,
        "last_annotation_ordinal": highest,
    }
    return binary, raw, stats


# --------------------------------------------------------------------------- #
# sequence discovery
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class UrFallSequence:
    sequence: str
    video: Path
    label: int

    @property
    def group_id(self) -> str:
        return group_id_for(self.sequence)

    @property
    def is_adl(self) -> bool:
        return is_adl_sequence(self.sequence)

    @property
    def label_name(self) -> str:
        return "non_fall" if self.is_adl else "fall"


def discover_sequences(raw_dir: str | Path, *, limit: int | None = None) -> list[UrFallSequence]:
    root = Path(raw_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"UR Fall raw directory not found: {root}")
    found: list[UrFallSequence] = []
    for path in sorted(root.glob("*.mp4")):
        match = _VIDEO_PATTERN.match(path.name)
        if match is None:
            continue
        sequence = match.group("sequence").lower()
        found.append(
            UrFallSequence(
                sequence=sequence,
                video=path,
                label=0 if is_adl_sequence(sequence) else 1,
            )
        )
    if not found:
        raise RuntimeError(
            f"No UR Fall camera-0 RGB videos found under {root}. "
            "Expected names like 'fall-01-cam0.mp4' and 'adl-01-cam0.mp4'."
        )
    if limit is not None:
        found = found[: int(limit)]
    return found


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
def _blank_landmarks() -> np.ndarray:
    return np.zeros((33, 4), dtype=np.float32)


def extract_sequence(
    item: UrFallSequence,
    annotations: dict[int, int],
    *,
    estimator: Any,
    settings: Settings,
    positive_labels: Iterable[int],
    stride: int = 1,
) -> tuple[PoseSample, dict[str, Any]]:
    from ai.sources.video_source import VideoFileSource

    source = VideoFileSource(item.video, settings)
    frames: list[PoseFrame] = []
    decoded = detected = 0
    try:
        while True:
            source_frame = source.read()
            if source_frame is None:
                break
            if decoded % stride == 0:
                pose = estimator.process(
                    source_frame.frame,
                    timestamp=float(source_frame.timestamp),
                    frame_index=int(source_frame.index),
                )
                if pose is not None:
                    frames.append(pose)
                    detected += 1
                else:
                    frames.append(
                        PoseFrame(
                            landmarks=_blank_landmarks(),
                            timestamp=float(source_frame.timestamp),
                            frame_index=int(source_frame.index),
                        )
                    )
            decoded += 1
    finally:
        source.close()

    if not frames:
        raise RuntimeError(f"{item.video}: no frames decoded")
    binary, raw, align_stats = align_frame_labels(
        annotations,
        len(frames),
        positive_labels=positive_labels,
        is_adl=item.is_adl,
        context=item.group_id,
    )
    sample = PoseSample(
        frames=frames,
        label=int(item.label),
        group_id=item.group_id,
        source=f"UR Fall/{item.video.name}",
        frame_labels=binary,
    )
    stats = {
        "sequence": item.sequence,
        "group_id": item.group_id,
        "kind": "adl" if item.is_adl else "fall",
        "clip_label": int(item.label),
        "video": str(item.video),
        "decoded_frames": decoded,
        "kept_frames": len(frames),
        "stride": int(stride),
        "pose_detected_frames": detected,
        "pose_detection_rate": detected / len(frames) if frames else 0.0,
        "alignment": align_stats,
        "raw_labels": raw,
    }
    return sample, stats


def save_sample(
    sample: PoseSample,
    item: UrFallSequence,
    stats: dict[str, Any],
    out_dir: Path,
    *,
    positive_labels: Iterable[int],
) -> Path:
    directory = out_dir / item.label_name
    directory.mkdir(parents=True, exist_ok=True)
    npy_path = directory / f"{item.group_id}.npy"
    array = sample.to_array().astype(np.float32)
    np.save(npy_path, array)
    sidecar = {
        "label": int(sample.label),
        "group_id": sample.group_id,
        "source": sample.source,
        "dataset": "UR Fall Detection",
        "dataset_role": "external_test",
        "sequence": item.sequence,
        "kind": "adl" if item.is_adl else "fall",
        "frames": int(array.shape[0]),
        "landmark_shape": list(array.shape),
        "synthetic": False,
        "frame_labels": [int(value) for value in np.asarray(sample.frame_labels).reshape(-1)],
        "raw_frame_labels": [int(value) for value in stats["raw_labels"]],
        "positive_frames": int(np.asarray(sample.frame_labels).sum()),
        "positive_label_ids": sorted(int(value) for value in positive_labels),
        "pose_detected_frames": int(stats["pose_detected_frames"]),
        "pose_detection_rate": float(stats["pose_detection_rate"]),
        "decoded_frames": int(stats["decoded_frames"]),
        "alignment_stats": stats["alignment"],
        "notes": [
            "Raw labels are UR Fall's own: -1 not lying, 0 falling transition, 1 lying.",
            "Binary frame_labels: fall sequences positive when raw label is in "
            f"{sorted(int(v) for v in positive_labels)}; ADL sequences are always negative.",
            "This dataset is an external test set; it was not used for training or "
            "threshold selection.",
        ],
    }
    npy_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return npy_path


def write_reports(
    *,
    out_dir: Path,
    records: Sequence[dict[str, Any]],
    skipped: Sequence[dict[str, str]],
    elapsed: float,
    positive_labels: Iterable[int],
) -> tuple[Path, Path]:
    manifest_path = out_dir / "manifest.csv"
    columns = [
        "group_id", "sequence", "kind", "label", "frames", "positive_frames",
        "pose_detected_frames", "pose_detection_rate", "video", "npy",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    total_frames = sum(int(record["frames"]) for record in records)
    total_positive = sum(int(record["positive_frames"]) for record in records)
    total_detected = sum(int(record["pose_detected_frames"]) for record in records)
    summary = {
        "dataset": "UR Fall Detection",
        "source": "https://fenix.ur.edu.pl/~mkepski/ds/uf.html",
        "role": "external_test_only",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(elapsed, 2),
        "output_dir": str(out_dir),
        "sequences": len(records),
        "fall_sequences": sum(1 for record in records if record["kind"] == "fall"),
        "adl_sequences": sum(1 for record in records if record["kind"] == "adl"),
        "frames": total_frames,
        "positive_frames": total_positive,
        "positive_rate": (total_positive / total_frames) if total_frames else 0.0,
        "pose_detected_frames": total_detected,
        "pose_detection_rate": (total_detected / total_frames) if total_frames else 0.0,
        "positive_label_ids": sorted(int(value) for value in positive_labels),
        "label_semantics": {
            "-1": "not lying / no fall in progress",
            "0": "fall transition (going down)",
            "1": "lying (on the ground, or deliberately on a bed/floor in ADL)",
        },
        "label_policy": (
            "Fall sequences: binary positive when the raw label is in "
            f"{sorted(int(v) for v in positive_labels)}. ADL sequences: all frames negative "
            "(deliberate lying is a hard negative for an event detector)."
        ),
        "skipped": list(skipped),
        "notes": [
            "Only (T, 33, 4) landmarks and metadata were written; no raw frames.",
            "Group ids are urfall_fall_XX / urfall_adl_XX; no 'synthetic' token.",
            "This corpus must never be used for training or threshold tuning.",
        ],
    }
    summary_path = out_dir / "ingestion_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest_path, summary_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", default="data/raw/ur_fall")
    parser.add_argument("--out-dir", default="data/processed/ur_fall")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--positive-labels", default="0,1",
        help="raw labels treated as positive in fall sequences (default: 0,1)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def _parse_labels(value: str) -> set[int]:
    labels = {int(part) for part in value.split(",") if part.strip()}
    if not labels or not labels <= VALID_LABELS:
        raise ValueError(f"--positive-labels must be a subset of -1,0,1, got {value!r}")
    return labels


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()
    if args.quiet:
        import logging

        logging.getLogger("fallguard").setLevel(logging.WARNING)

    try:
        positive_labels = _parse_labels(args.positive_labels)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    raw_dir = Path(args.raw_dir).expanduser()
    try:
        annotations = load_annotations(raw_dir)
        sequences = discover_sequences(raw_dir, limit=args.limit)
    except Exception as exc:
        logger.error("%s", exc)
        return 2

    missing = [item.sequence for item in sequences if item.sequence not in annotations]
    if missing:
        logger.error("No annotations for sequences: %s", missing)
        return 2

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"sequences      : {len(sequences)}")
    print(f"positive labels: {sorted(positive_labels)} (fall sequences only)")
    print(f"output         : {out_dir}")

    if args.dry_run:
        for item in sequences:
            frames = annotations[item.sequence]
            counts = {value: sum(1 for v in frames.values() if v == value) for value in (-1, 0, 1)}
            print(
                f"  [dry-run] {item.group_id:18s} kind={item.label_name:8s} "
                f"annotated={len(frames):4d} raw={counts}"
            )
        return 0

    settings = get_settings()
    try:
        estimator = PoseEstimator(settings)
    except PoseModelUnavailableError as exc:
        logger.error("%s", exc)
        logger.error("Fetch the pose asset first: python scripts/download_mediapipe_model.py")
        return 2

    started = time.time()
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    try:
        for index, item in enumerate(sequences, start=1):
            target = out_dir / item.label_name / f"{item.group_id}.npy"
            if target.is_file() and not args.overwrite:
                existing = (
                    json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
                    if target.with_suffix(".json").is_file() else {}
                )
                logger.info("[%d/%d] %s already present; skipping", index, len(sequences), item.group_id)
                records.append(
                    {
                        "group_id": item.group_id,
                        "sequence": item.sequence,
                        "kind": "adl" if item.is_adl else "fall",
                        "label": item.label,
                        "frames": int(existing.get("frames") or 0),
                        "positive_frames": int(existing.get("positive_frames") or 0),
                        "pose_detected_frames": int(existing.get("pose_detected_frames") or 0),
                        "pose_detection_rate": float(existing.get("pose_detection_rate") or 0.0),
                        "video": str(item.video),
                        "npy": str(target),
                    }
                )
                continue
            clip_started = time.time()
            try:
                sample, stats = extract_sequence(
                    item, annotations[item.sequence],
                    estimator=estimator, settings=settings,
                    positive_labels=positive_labels, stride=args.stride,
                )
            except Exception as exc:
                logger.error("[%d/%d] %s failed: %s", index, len(sequences), item.group_id, exc)
                skipped.append({"sequence": item.sequence, "reason": f"{type(exc).__name__}: {exc}"})
                continue
            npy_path = save_sample(
                sample, item, stats, out_dir, positive_labels=positive_labels
            )
            records.append(
                {
                    "group_id": item.group_id,
                    "sequence": item.sequence,
                    "kind": "adl" if item.is_adl else "fall",
                    "label": item.label,
                    "frames": int(stats["kept_frames"]),
                    "positive_frames": int(stats["alignment"]["binary_positive_frames"]),
                    "pose_detected_frames": int(stats["pose_detected_frames"]),
                    "pose_detection_rate": float(stats["pose_detection_rate"]),
                    "video": str(item.video),
                    "npy": str(npy_path),
                }
            )
            print(
                f"  [{index:2d}/{len(sequences)}] {item.group_id:18s} "
                f"frames={stats['kept_frames']:4d} pos={stats['alignment']['binary_positive_frames']:4d} "
                f"pose={100*stats['pose_detection_rate']:5.1f}% "
                f"({time.time()-clip_started:4.1f}s)"
            )
    finally:
        close = getattr(estimator, "close", None)
        if callable(close):
            close()

    if not records:
        logger.error("No UR Fall sequences were ingested.")
        return 1

    manifest_path, summary_path = write_reports(
        out_dir=out_dir, records=records, skipped=skipped,
        elapsed=time.time() - started, positive_labels=positive_labels,
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print("-" * 78)
    print(f"sequences      : {summary['sequences']} "
          f"({summary['fall_sequences']} fall / {summary['adl_sequences']} adl)")
    print(f"frames         : {summary['frames']:,}")
    print(f"positive frames: {summary['positive_frames']:,} ({100*summary['positive_rate']:.1f}%)")
    print(f"pose detection : {100*summary['pose_detection_rate']:.1f}%")
    print(f"manifest       : {manifest_path}")
    print(f"summary        : {summary_path}")
    return 0 if not skipped else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
