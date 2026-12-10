#!/usr/bin/env python
"""Convert the CAUCAFall v5 dataset into FallGuard AI landmark samples.

What this script does
---------------------
CAUCAFall stores one folder per (subject, activity) containing a short ``.avi`` clip plus
one YOLO-format ``.txt`` label file per frame and a ``classes.txt``. This script:

1. Walks ``<raw-dir>/Subject <n>/<Activity>/`` (the layout the dataset authors document).
2. Reads ``classes.txt`` and the per-frame ``.txt`` files to build an **exact per-frame**
   binary label timeline (``0`` = no fall, ``1`` = fall). Nothing is guessed: the class map
   is read from the dataset's own ``classes.txt`` and validated against the frame files.
3. Decodes the ``.avi`` with the project's own :class:`~ai.pose.pose_estimator.PoseEstimator`
   in VIDEO mode, so training and serving share one pose implementation.
4. Keeps frames where no pose was detected as zero landmark rows with ``visibility = 0``
   instead of dropping them, so the label timeline stays aligned with the video.
5. Writes ``(T, 33, 4)`` float32 ``.npy`` arrays plus JSON sidecars in the exact layout
   ``scripts/train.py --data`` and ``scripts/evaluate.py --data`` already consume.
6. Writes ``manifest.csv`` and ``ingestion_summary.json`` with counts, pose-detection rate,
   fall/non-fall frame ratio, and every skipped or corrupt clip.

``group_id`` is strictly the subject (``caucafall_s01`` … ``caucafall_s10``) so the
group-disjoint split can never leak one person across train/val/test, and so provenance is
reported as ``real`` (no ``synthetic`` token anywhere).

Only landmark arrays and metadata are written. Raw video frames are never persisted.

Verified schema (2026-11-29, CAUCAFall v5)
------------------------------------------
- ``classes.txt`` contains ``nofall`` then ``fall`` → class id ``0`` = no fall,
  class id ``1`` = fall. ADL clips (Hop, Kneel, Pick up object, Sit down, Walk) contain only
  class ``0``; fall clips start at class ``0`` and switch to class ``1`` once the person
  actually goes down, staying ``1`` to the end of the clip.
- A frame label file is ``<class_id> <cx> <cy> <w> <h>`` in normalised YOLO coordinates.
- The numeric suffix of a label file is ``<subject><5-digit frame ordinal>``, so frame
  ordinal ``1`` is the first decoded video frame.

Examples
--------
    # Smoke test on two clips
    python scripts/prepare_caucafall.py --limit 2

    # Full ingestion
    python scripts/prepare_caucafall.py --raw-dir data/raw/caucafall/extracted \\
        --out-dir data/processed/caucafall

    # Re-run and replace existing outputs
    python scripts/prepare_caucafall.py --overwrite
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import dataclass, field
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

#: Activity tokens as they appear in the ``.avi`` filenames.
FALL_ACTIVITIES = frozenset(
    {"FallBackwards", "FallForward", "FallLeft", "FallRight", "FallSitting"}
)
ADL_ACTIVITIES = frozenset({"Hop", "Kneel", "Pickupobject", "SitDown", "Walk"})
ALL_ACTIVITIES = FALL_ACTIVITIES | ADL_ACTIVITIES

#: Folder names used by the dataset authors, keyed by the ``.avi`` activity token.
ACTIVITY_FOLDERS: dict[str, str] = {
    "FallBackwards": "Fall backwards",
    "FallForward": "Fall forward",
    "FallLeft": "Fall left",
    "FallRight": "Fall Right",
    "FallSitting": "Fall sitting",
    "Hop": "Hop",
    "Kneel": "Kneel",
    "Pickupobject": "Pick up object",
    "SitDown": "Sit down",
    "Walk": "Walk",
}

#: Frame-ordinal stride baked into the label filenames (``<subject><5 digits>``).
FRAME_ORDINAL_BASE = 100_000

_LABEL_LINE = re.compile(
    r"^\s*(?P<cls>\d+)\s+(?P<cx>-?\d*\.?\d+)\s+(?P<cy>-?\d*\.?\d+)\s+"
    r"(?P<w>-?\d*\.?\d+)\s+(?P<h>-?\d*\.?\d+)\s*$"
)
_TRAILING_DIGITS = re.compile(r"(\d+)\s*$")


# --------------------------------------------------------------------------- #
# label parsing
# --------------------------------------------------------------------------- #
class LabelSchemaError(RuntimeError):
    """Raised when the dataset's label files do not match the verified schema."""


def parse_label_line(line: str, *, context: str) -> tuple[int, tuple[float, float, float, float]]:
    """Parse one YOLO label line into ``(class_id, (cx, cy, w, h))``.

    An empty or whitespace-only line is an annotation gap, not a crash: callers treat the
    frame as unlabelled. Any other malformed content is an error, because silently guessing
    would corrupt the label timeline.
    """
    text = line.strip()
    if not text:
        raise ValueError(f"{context}: empty label line")
    match = _LABEL_LINE.match(text)
    if match is None:
        raise ValueError(f"{context}: not a 'class cx cy w h' line: {text!r}")
    class_id = int(match.group("cls"))
    box = (
        float(match.group("cx")),
        float(match.group("cy")),
        float(match.group("w")),
        float(match.group("h")),
    )
    return class_id, box


def parse_classes_file(path: Path) -> dict[int, str]:
    """Read ``classes.txt`` into ``{class_id: name}``.

    The file lists one class name per line; the line number is the class id used by the
    per-frame label files. CRLF and stray blank lines are tolerated.
    """
    raw = path.read_text(encoding="utf-8", errors="replace")
    names = [line.strip() for line in raw.splitlines()]
    while names and not names[-1]:
        names.pop()
    if not names:
        raise LabelSchemaError(f"{path}: classes.txt is empty")
    return {index: name for index, name in enumerate(names)}


def class_map_from_names(names: dict[int, str], *, context: str = "") -> dict[int, int]:
    """Map dataset class ids onto FallGuard's binary ``{0: non-fall, 1: fall}``.

    Only ids that ``classes.txt`` actually declares are mapped. Nothing is invented:

    * fall clips ship ``nofall`` + ``fall`` → ``{0: 0, 1: 1}``;
    * ADL clips ship ``nofall`` only → ``{0: 0}``, and any class-1 frame would then be an
      undeclared class and fail loudly in :func:`read_clip_annotations`.

    Raises :class:`LabelSchemaError` when a class name cannot be interpreted, so a future
    dataset revision that renames or reorders classes fails instead of flipping labels.
    """
    mapping: dict[int, int] = {}
    for class_id, name in names.items():
        token = name.strip().lower().replace("-", "_").replace(" ", "_")
        if token in {"nofall", "no_fall", "nonfall", "non_fall", "normal", "adl"}:
            mapping[class_id] = 0
        elif token in {"fall", "fallen", "falling"}:
            mapping[class_id] = 1
        else:
            raise LabelSchemaError(
                f"{context}: unknown class name {name!r} at index {class_id}; "
                "expected 'nofall' or 'fall'"
            )
    if 0 not in mapping.values():
        raise LabelSchemaError(f"{context}: classes.txt declares no non-fall class: {names}")
    return mapping


def frame_ordinal_from_name(name: str, *, subject: int, context: str) -> int:
    """Recover the 1-based frame ordinal from a label file name.

    CAUCAFall v5 uses three naming variants for the per-frame label files, and all three
    occur inside the same release:

    * ``<prefix><subject><5 digits>`` — ``cas100064.txt`` → 64, ``cams100243.txt`` → 243,
      ``sals1000001.txt`` (subject 10) → 1. The subject number is part of the numeric run.
    * ``<prefix><subject>-<5 digits>`` — ``cfs1-00048.txt`` → 48, ``cds5-00220.txt`` → 220.
      Only ``FallForwardS1`` and ``FallRightS5`` use this variant.
    * ``<prefix><subject><5 digits><letter>`` — three files in v5 carry a stray trailing
      letter: ``sals800096a.txt``, ``res800090a.txt``, ``cams900140w.txt``. The letter is a
      filename typo, not a second annotation: no plain-numbered twin exists for any of them.
      The digits still give the correct ordinal, so they are parsed and the anomaly is
      reported in the ingestion stats.
    """
    stem = Path(name).stem
    if stem and stem[-1].isalpha():
        stem = stem[:-1]
    if "-" in stem:
        tail = stem.rsplit("-", 1)[1]
        if not tail.isdigit():
            raise LabelSchemaError(f"{context}: no numeric frame suffix in {name!r}")
        ordinal = int(tail)
        if ordinal < 1:
            raise LabelSchemaError(f"{context}: frame ordinal must be >= 1, got {ordinal}")
        return ordinal

    match = _TRAILING_DIGITS.search(stem)
    if match is None:
        raise LabelSchemaError(f"{context}: no numeric frame suffix in {name!r}")
    value = int(match.group(1))
    ordinal = value - subject * FRAME_ORDINAL_BASE
    if ordinal < 1:
        raise LabelSchemaError(
            f"{context}: frame suffix {value} does not belong to subject {subject} "
            f"(expected at least {subject * FRAME_ORDINAL_BASE + 1})"
        )
    return ordinal


def read_clip_annotations(
    clip_dir: Path, *, subject: int
) -> tuple[dict[int, int], dict[str, Any]]:
    """Read every per-frame label file in a clip folder.

    Returns ``({frame_ordinal: binary_label}, stats)``. Frames whose label file is empty are
    recorded as gaps in ``stats`` and simply omitted from the mapping.
    """
    classes_path = clip_dir / "classes.txt"
    if not classes_path.is_file():
        raise LabelSchemaError(f"{clip_dir}: classes.txt is missing")
    class_map = class_map_from_names(
        parse_classes_file(classes_path), context=str(classes_path)
    )

    annotations: dict[int, int] = {}
    gaps: list[int] = []
    anomalies: list[str] = []
    unknown_classes: dict[int, int] = {}
    label_files = sorted(
        path for path in clip_dir.glob("*.txt") if path.name.lower() != "classes.txt"
    )
    if not label_files:
        raise LabelSchemaError(f"{clip_dir}: no per-frame .txt label files")

    for path in label_files:
        context = str(path)
        if path.stem and path.stem[-1].isalpha():
            anomalies.append(path.name)
        ordinal = frame_ordinal_from_name(path.name, subject=subject, context=context)
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            gaps.append(ordinal)
            continue
        # One box per frame in this dataset; if a future revision adds several, the frame is
        # a fall as soon as any box is a fall.
        frame_label = 0
        for line in text.splitlines():
            if not line.strip():
                continue
            class_id, _box = parse_label_line(line, context=context)
            if class_id not in class_map:
                unknown_classes[class_id] = unknown_classes.get(class_id, 0) + 1
                continue
            frame_label = max(frame_label, class_map[class_id])
        if ordinal in annotations and annotations[ordinal] != frame_label:
            raise LabelSchemaError(
                f"{clip_dir}: two label files disagree for frame {ordinal} "
                f"({annotations[ordinal]} vs {frame_label})"
            )
        annotations[ordinal] = frame_label

    if not annotations:
        raise LabelSchemaError(f"{clip_dir}: every label file was empty")
    if unknown_classes:
        raise LabelSchemaError(
            f"{clip_dir}: class ids {sorted(unknown_classes)} are not declared in classes.txt "
            f"({parse_classes_file(classes_path)})"
        )
    if anomalies:
        logger.warning(
            "%s: %d label file(s) carry a stray trailing letter (%s); the digits still give "
            "the correct frame ordinal",
            clip_dir.name, len(anomalies), ", ".join(anomalies),
        )
    stats = {
        "classes": parse_classes_file(classes_path),
        "class_map": class_map,
        "label_files": len(label_files),
        "annotated_frames": len(annotations),
        "empty_label_files": len(gaps),
        "empty_frame_ordinals": sorted(gaps)[:50],
        "anomalous_filenames": sorted(anomalies),
        "first_ordinal": min(annotations),
        "last_ordinal": max(annotations),
    }
    return annotations, stats


def align_frame_labels(
    annotations: dict[int, int],
    frame_count: int,
    *,
    context: str = "",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project sparse 1-based frame annotations onto ``frame_count`` decoded frames.

    Rule (documented, deterministic, and logged):

    - frame ``i`` (0-based) takes the annotation for ordinal ``i + 1`` when present;
    - an unannotated frame carries the previous annotation forward, because the dataset's
      annotators stop writing files at the end of some clips and the person's state does not
      change in that gap;
    - frames before the first annotation default to ``0`` (no fall observed yet).

    Returns the label array and a stats dict describing how many frames each rule filled.
    """
    if frame_count <= 0:
        raise ValueError(f"{context}: frame_count must be positive, got {frame_count}")
    labels = np.zeros(frame_count, dtype=np.int64)
    exact = carried = leading = 0
    last = 0
    for index in range(frame_count):
        ordinal = index + 1
        if ordinal in annotations:
            last = int(annotations[ordinal])
            exact += 1
        elif ordinal > max(annotations):
            # Beyond the annotated range: carry the final state forward.
            carried += 1
        elif ordinal < min(annotations):
            leading += 1
        else:
            carried += 1
        labels[index] = last
    stats = {
        "frames": frame_count,
        "annotated_frames_used": exact,
        "carried_forward_frames": carried,
        "leading_default_frames": leading,
        "fall_frames": int(labels.sum()),
        "fall_ratio": float(labels.mean()) if frame_count else 0.0,
    }
    if carried:
        logger.debug(
            "%s: carried the previous label across %d unannotated frame(s)",
            context or "clip", carried,
        )
    return labels, stats


# --------------------------------------------------------------------------- #
# clip discovery
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class CaucaFallClip:
    """One (subject, activity) recording."""

    subject: int
    activity: str
    directory: Path
    video: Path

    @property
    def group_id(self) -> str:
        return f"caucafall_s{self.subject:02d}"

    @property
    def label(self) -> int:
        return 1 if self.activity in FALL_ACTIVITIES else 0

    @property
    def label_name(self) -> str:
        return "fall" if self.label == 1 else "non_fall"

    @property
    def slug(self) -> str:
        # "FallForward" -> "fall_forward", "Pickupobject" -> "pickupobject"
        spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", self.activity)
        return re.sub(r"[^a-z0-9]+", "_", spaced.lower()).strip("_")

    @property
    def stem(self) -> str:
        return f"{self.group_id}__{self.slug}"


_SUBJECT_DIR = re.compile(r"^subject\s*_?(\d+)$", re.IGNORECASE)


def parse_subject_dir(name: str) -> int | None:
    match = _SUBJECT_DIR.match(name.strip())
    return int(match.group(1)) if match else None


def resolve_activity(name: str) -> str | None:
    """Map a folder name back to its ``.avi`` activity token."""
    token = re.sub(r"[^a-z0-9]+", "", name.lower())
    for activity, folder in ACTIVITY_FOLDERS.items():
        if token == re.sub(r"[^a-z0-9]+", "", folder.lower()):
            return activity
    return None


def discover_clips(
    raw_dir: str | Path,
    *,
    subjects: Iterable[int] | None = None,
    activities: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[CaucaFallClip]:
    """Find every clip under ``<raw_dir>/Subject <n>/<Activity>/``."""
    root = Path(raw_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"raw dataset directory not found: {root}")

    wanted_subjects = set(subjects) if subjects else None
    wanted_activities = set(activities) if activities else None
    unknown = (wanted_activities or set()) - ALL_ACTIVITIES
    if unknown:
        raise ValueError(f"unknown activities {sorted(unknown)}; known: {sorted(ALL_ACTIVITIES)}")

    clips: list[CaucaFallClip] = []
    skipped: list[str] = []
    for subject_dir in sorted(root.iterdir()):
        if not subject_dir.is_dir():
            continue
        subject = parse_subject_dir(subject_dir.name)
        if subject is None:
            skipped.append(f"{subject_dir.name}: not a 'Subject N' directory")
            continue
        if wanted_subjects is not None and subject not in wanted_subjects:
            continue
        for activity_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
            activity = resolve_activity(activity_dir.name)
            if activity is None:
                skipped.append(f"{activity_dir}: unknown activity folder")
                continue
            if wanted_activities is not None and activity not in wanted_activities:
                continue
            videos = sorted(activity_dir.glob("*.avi"))
            if len(videos) != 1:
                skipped.append(
                    f"{activity_dir}: expected exactly one .avi, found {len(videos)}"
                )
                continue
            clips.append(
                CaucaFallClip(
                    subject=subject, activity=activity,
                    directory=activity_dir, video=videos[0],
                )
            )

    for item in skipped:
        logger.warning("Skipping %s", item)
    if limit is not None:
        if limit < 1:
            raise ValueError(f"--limit must be >= 1, got {limit}")
        clips = clips[:limit]
    if not clips:
        raise RuntimeError(
            f"No CAUCAFall clips found under {root}. Expected 'Subject 1/Fall forward/*.avi'."
        )
    return clips


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
def _blank_landmarks() -> np.ndarray:
    return np.zeros((33, 4), dtype=np.float32)


def extract_clip(
    clip: CaucaFallClip,
    *,
    estimator: Any,
    settings: Settings,
    stride: int = 1,
) -> tuple[PoseSample, dict[str, Any]]:
    """Decode one clip into a :class:`PoseSample` with per-frame labels."""
    from ai.sources.video_source import VideoFileSource

    annotations, label_stats = read_clip_annotations(clip.directory, subject=clip.subject)

    source = VideoFileSource(clip.video, settings)
    frames: list[PoseFrame] = []
    decoded = 0
    detected = 0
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
                    # Keep the timeline intact: a dropout is data, not a reason to shift labels.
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

    if decoded == 0:
        raise RuntimeError(f"{clip.video}: no frames could be decoded")
    if not frames:
        raise RuntimeError(f"{clip.video}: no frames survived stride={stride}")

    labels, align_stats = align_frame_labels(
        annotations, len(frames), context=f"{clip.group_id}/{clip.activity}"
    )
    if labels.shape[0] != len(frames):  # pragma: no cover - defensive
        raise RuntimeError(
            f"{clip.video}: label/frame mismatch ({labels.shape[0]} vs {len(frames)})"
        )

    sample = PoseSample(
        frames=frames,
        label=clip.label,
        group_id=clip.group_id,
        source=f"Subject {clip.subject}/{ACTIVITY_FOLDERS[clip.activity]}/{clip.video.name}",
        frame_labels=labels,
    )
    stats = {
        "subject": clip.subject,
        "group_id": clip.group_id,
        "activity": clip.activity,
        "activity_folder": ACTIVITY_FOLDERS[clip.activity],
        "clip_label": clip.label,
        "video": str(clip.video),
        "decoded_frames": decoded,
        "kept_frames": len(frames),
        "stride": stride,
        "pose_detected_frames": detected,
        "pose_detection_rate": detected / len(frames) if frames else 0.0,
        "annotation": label_stats,
        "alignment": align_stats,
        "frame_count_matches_annotations": decoded == label_stats["last_ordinal"],
    }
    if decoded != label_stats["last_ordinal"]:
        logger.warning(
            "%s: decoded %d frames but the last label file is ordinal %d",
            clip.video.name, decoded, label_stats["last_ordinal"],
        )
    return sample, stats


def save_sample(sample: PoseSample, clip: CaucaFallClip, out_dir: Path) -> Path:
    """Write ``<out>/<fall|non_fall>/<group_id>__<activity>.npy`` plus a JSON sidecar."""
    directory = out_dir / clip.label_name
    directory.mkdir(parents=True, exist_ok=True)
    npy_path = directory / f"{clip.stem}.npy"
    array = sample.to_array().astype(np.float32)
    np.save(npy_path, array)
    sidecar = {
        "label": int(sample.label),
        "group_id": sample.group_id,
        "source": sample.source,
        "subject": clip.subject,
        "activity": clip.activity,
        "dataset": "CAUCAFall",
        "dataset_version": 5,
        "dataset_doi": "10.17632/7w7fccy7ky.5",
        "frames": int(array.shape[0]),
        "landmark_shape": list(array.shape),
        "synthetic": False,
        "frame_labels": [int(value) for value in np.asarray(sample.frame_labels).reshape(-1)],
        "positive_frames": int(np.asarray(sample.frame_labels).sum()),
    }
    npy_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return npy_path


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def write_reports(
    *,
    out_dir: Path,
    records: Sequence[dict[str, Any]],
    skipped: Sequence[dict[str, str]],
    elapsed: float,
) -> tuple[Path, Path]:
    manifest_path = out_dir / "manifest.csv"
    columns = [
        "group_id", "subject", "activity", "label", "frames", "fall_frames",
        "pose_detected_frames", "pose_detection_rate", "video", "npy",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    by_subject: dict[str, dict[str, int]] = {}
    for record in records:
        entry = by_subject.setdefault(
            record["group_id"], {"clips": 0, "frames": 0, "fall_frames": 0, "fall_clips": 0}
        )
        entry["clips"] += 1
        entry["frames"] += int(record["frames"])
        entry["fall_frames"] += int(record["fall_frames"])
        entry["fall_clips"] += int(int(record["label"]) == 1)

    total_frames = sum(int(r["frames"]) for r in records)
    total_fall = sum(int(r["fall_frames"]) for r in records)
    total_detected = sum(int(r["pose_detected_frames"]) for r in records)
    summary = {
        "dataset": "CAUCAFall",
        "dataset_version": 5,
        "doi": "10.17632/7w7fccy7ky.5",
        "licence": "CC BY 4.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(elapsed, 2),
        "output_dir": str(out_dir),
        "clips": len(records),
        "subjects": sorted(by_subject),
        "subject_count": len(by_subject),
        "frames": total_frames,
        "fall_frames": total_fall,
        "non_fall_frames": total_frames - total_fall,
        "fall_frame_ratio": (total_fall / total_frames) if total_frames else 0.0,
        "pose_detected_frames": total_detected,
        "pose_detection_rate": (total_detected / total_frames) if total_frames else 0.0,
        "fall_clips": sum(1 for r in records if int(r["label"]) == 1),
        "non_fall_clips": sum(1 for r in records if int(r["label"]) == 0),
        "per_subject": by_subject,
        "per_activity": _aggregate_activity(records),
        "skipped": list(skipped),
        "label_mapping": {"0": "nofall (per-frame class id 0)", "1": "fall (per-frame class id 1)"},
        "notes": [
            "Labels are the dataset's own per-frame YOLO class ids, mapped 0->non-fall and "
            "1->fall from the clip's classes.txt. Nothing was inferred from the activity name.",
            "Frames with no detected pose are kept as zero landmark rows with visibility 0 so "
            "the label timeline stays aligned with the video.",
            "Only landmark arrays and metadata were written; no raw video frames were stored.",
        ],
    }
    summary_path = out_dir / "ingestion_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest_path, summary_path


def _aggregate_activity(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for record in records:
        entry = out.setdefault(
            record["activity"],
            {"clips": 0, "frames": 0, "fall_frames": 0, "pose_detected_frames": 0},
        )
        entry["clips"] += 1
        entry["frames"] += int(record["frames"])
        entry["fall_frames"] += int(record["fall_frames"])
        entry["pose_detected_frames"] += int(record["pose_detected_frames"])
    for entry in out.values():
        frames = entry["frames"] or 1
        entry["fall_frame_ratio"] = entry["fall_frames"] / frames
        entry["pose_detection_rate"] = entry["pose_detected_frames"] / frames
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", default="data/raw/caucafall/extracted",
                        help="Root of the extracted CAUCAFall tree")
    parser.add_argument("--out-dir", default="data/processed/caucafall",
                        help="Where to write .npy samples, sidecars, manifest and summary")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N clips (smoke testing)")
    parser.add_argument("--subjects", default=None,
                        help="Comma-separated subject numbers, e.g. '1,2'")
    parser.add_argument("--activities", default=None,
                        help="Comma-separated activity tokens, e.g. 'FallForward,Walk'")
    parser.add_argument("--stride", type=int, default=1,
                        help="Keep every Nth decoded frame (default: 1, recommended)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing .npy/.json outputs")
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse labels and report the plan without loading MediaPipe")
    parser.add_argument("--quiet", action="store_true", help="Reduce log noise")
    return parser


def _split_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    if args.quiet:
        import logging

        logging.getLogger("fallguard").setLevel(logging.WARNING)

    subjects_raw = _split_csv(args.subjects)
    try:
        subjects = [int(value) for value in subjects_raw] if subjects_raw else None
    except ValueError:
        logger.error("--subjects must be comma-separated integers, got %r", args.subjects)
        return 2

    try:
        clips = discover_clips(
            args.raw_dir,
            subjects=subjects,
            activities=_split_csv(args.activities),
            limit=args.limit,
        )
    except Exception as exc:
        logger.error("Cannot discover CAUCAFall clips: %s", exc)
        return 2

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"clips           : {len(clips)}")
    print(f"subjects        : {sorted({c.subject for c in clips})}")
    print(f"activities      : {sorted({c.activity for c in clips})}")
    print(f"output          : {out_dir}")
    print(f"stride          : {args.stride}")

    if args.dry_run:
        for clip in clips:
            try:
                annotations, stats = read_clip_annotations(clip.directory, subject=clip.subject)
            except Exception as exc:
                print(f"  [dry-run] FAIL {clip.group_id}/{clip.activity}: {exc}")
                continue
            fall = sum(1 for v in annotations.values() if v == 1)
            print(
                f"  [dry-run] {clip.group_id}/{clip.activity:14s} label={clip.label} "
                f"frames={stats['annotated_frames']:4d} fall={fall:4d} "
                f"classes={stats['class_map']}"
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
        for index, clip in enumerate(clips, start=1):
            target = out_dir / clip.label_name / f"{clip.stem}.npy"
            if target.is_file() and not args.overwrite:
                existing = json.loads(
                    target.with_suffix(".json").read_text(encoding="utf-8")
                ) if target.with_suffix(".json").is_file() else {}
                logger.info("[%d/%d] %s already present; skipping", index, len(clips), clip.stem)
                records.append(
                    {
                        "group_id": clip.group_id,
                        "subject": clip.subject,
                        "activity": clip.activity,
                        "label": clip.label,
                        "frames": int(existing.get("frames") or 0),
                        "fall_frames": int(existing.get("positive_frames") or 0),
                        "pose_detected_frames": int(
                            existing.get("pose_detected_frames") or 0
                        ),
                        "pose_detection_rate": float(
                            existing.get("pose_detection_rate") or 0.0
                        ),
                        "video": str(clip.video),
                        "npy": str(target),
                    }
                )
                continue

            clip_started = time.time()
            try:
                sample, stats = extract_clip(
                    clip, estimator=estimator, settings=settings, stride=args.stride
                )
            except Exception as exc:
                logger.error("[%d/%d] %s failed: %s", index, len(clips), clip.stem, exc)
                skipped.append({"clip": clip.stem, "reason": f"{type(exc).__name__}: {exc}"})
                continue

            npy_path = save_sample(sample, clip, out_dir)
            sidecar_path = npy_path.with_suffix(".json")
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            payload.update(
                {
                    "pose_detected_frames": stats["pose_detected_frames"],
                    "pose_detection_rate": stats["pose_detection_rate"],
                    "decoded_frames": stats["decoded_frames"],
                    "annotation_stats": {
                        "label_files": stats["annotation"]["label_files"],
                        "empty_label_files": stats["annotation"]["empty_label_files"],
                        "class_map": stats["annotation"]["class_map"],
                    },
                    "alignment_stats": stats["alignment"],
                }
            )
            sidecar_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            records.append(
                {
                    "group_id": clip.group_id,
                    "subject": clip.subject,
                    "activity": clip.activity,
                    "label": clip.label,
                    "frames": int(stats["kept_frames"]),
                    "fall_frames": int(stats["alignment"]["fall_frames"]),
                    "pose_detected_frames": int(stats["pose_detected_frames"]),
                    "pose_detection_rate": float(stats["pose_detection_rate"]),
                    "video": str(clip.video),
                    "npy": str(npy_path),
                }
            )
            print(
                f"  [{index:3d}/{len(clips)}] {clip.group_id}/{clip.activity:14s} "
                f"label={clip.label} frames={stats['kept_frames']:4d} "
                f"fall={stats['alignment']['fall_frames']:4d} "
                f"pose={100*stats['pose_detection_rate']:5.1f}% "
                f"({time.time()-clip_started:5.1f}s)"
            )
    finally:
        close = getattr(estimator, "close", None)
        if callable(close):
            close()

    if not records:
        logger.error("No clips were ingested.")
        return 1

    manifest_path, summary_path = write_reports(
        out_dir=out_dir, records=records, skipped=skipped, elapsed=time.time() - started
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    print("-" * 78)
    print(f"clips ingested  : {summary['clips']}")
    print(f"subjects        : {summary['subject_count']}")
    print(f"frames          : {summary['frames']:,}")
    print(f"fall frames     : {summary['fall_frames']:,} ({100*summary['fall_frame_ratio']:.1f}%)")
    print(f"pose detection  : {100*summary['pose_detection_rate']:.1f}%")
    print(f"skipped         : {len(skipped)}")
    for item in skipped:
        print(f"  skip: {item['clip']}: {item['reason']}")
    print(f"manifest        : {manifest_path}")
    print(f"summary         : {summary_path}")
    if skipped:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
