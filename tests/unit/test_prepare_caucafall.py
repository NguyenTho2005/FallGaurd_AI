"""Unit tests for the CAUCAFall ingestion script.

Everything here runs against tiny fixtures built on the fly: no real dataset, no network,
no MediaPipe asset and no GPU. The fixtures reproduce the *verified* CAUCAFall v5 schema:

    Subject <n>/<Activity>/<Activity>S<n>.avi
    Subject <n>/<Activity>/classes.txt          -> "nofall\\nfall"
    Subject <n>/<Activity>/<prefix><n>00001.txt -> "<class_id> <cx> <cy> <w> <h>"

The label-mapping tests are deliberately strict: they encode the empirical evidence that
class id 0 is a non-fall frame and class id 1 is a fall frame, so a regression that flips
them fails loudly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ai.config import Settings
from ai.pose.landmarks import PoseFrame, PoseSample
from scripts.prepare_caucafall import (
    ADL_ACTIVITIES,
    ALL_ACTIVITIES,
    FALL_ACTIVITIES,
    CaucaFallClip,
    LabelSchemaError,
    align_frame_labels,
    class_map_from_names,
    discover_clips,
    extract_clip,
    frame_ordinal_from_name,
    parse_classes_file,
    parse_label_line,
    parse_subject_dir,
    read_clip_annotations,
    resolve_activity,
    save_sample,
    write_reports,
)
from tests.conftest import STANDING, landmark_array


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _write_video(path: Path, frames: int, *, size: tuple[int, int] = (64, 48)) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, size)
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((size[1], size[0], 3), (index * 9) % 255, dtype=np.uint8))
    writer.release()
    return path


def _write_label(directory: Path, name: str, class_id: int | None) -> None:
    """Write a YOLO label file; ``class_id=None`` writes an empty file (annotation gap)."""
    path = directory / name
    if class_id is None:
        path.write_text("", encoding="utf-8")
        return
    path.write_text(f"{class_id} 0.450000 0.500000 0.200000 0.400000\n", encoding="utf-8")


def build_fake_dataset(root: Path) -> Path:
    """Create a miniature CAUCAFall-shaped tree with one fall and one ADL clip."""
    # Subject 1, Fall forward: 10 frames, class 0 for the first 6, class 1 for the last 4.
    fall_dir = root / "Subject 1" / "Fall forward"
    _write_video(fall_dir / "FallForwardS1.avi", 10)
    (fall_dir / "classes.txt").write_text("nofall\nfall\n", encoding="utf-8")
    for ordinal in range(1, 11):
        _write_label(fall_dir, f"cfs1-{ordinal:05d}.txt", 1 if ordinal >= 7 else 0)

    # Subject 2, Walk: 8 frames, all class 0, and a truncated classes.txt ("nofall" only).
    walk_dir = root / "Subject 2" / "Walk"
    _write_video(walk_dir / "WalkS2.avi", 8)
    (walk_dir / "classes.txt").write_text("nofall\n", encoding="utf-8")
    for ordinal in range(1, 9):
        _write_label(walk_dir, f"cams2{ordinal:05d}.txt", 0)

    return root


class StubEstimator:
    """Deterministic stand-in for MediaPipe: no model file, no GPU."""

    def __init__(self, miss_every: int = 0) -> None:
        self.miss_every = miss_every
        self.calls = 0
        self.closed = False

    def process(self, frame, *, timestamp=None, frame_index=0):
        self.calls += 1
        if self.miss_every and (self.calls % self.miss_every) == 0:
            return None
        return PoseFrame(
            landmarks=landmark_array(STANDING),
            timestamp=float(timestamp if timestamp is not None else frame_index),
            frame_index=int(frame_index),
        )

    def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------- #
# label parsing
# --------------------------------------------------------------------------- #
def test_parse_label_line_reads_yolo_box():
    class_id, box = parse_label_line(
        "1 0.445139 0.597917 0.223611 0.404167", context="t"
    )
    assert class_id == 1
    assert box == pytest.approx((0.445139, 0.597917, 0.223611, 0.404167))


@pytest.mark.parametrize("line", ["", "   ", "not a label", "1 0.5 0.5 0.1"])
def test_parse_label_line_rejects_malformed(line: str):
    with pytest.raises(ValueError):
        parse_label_line(line, context="t")


def test_parse_classes_file_reads_documented_order(tmp_path: Path):
    path = tmp_path / "classes.txt"
    path.write_text("nofall\r\nfall\r\n", encoding="utf-8")
    assert parse_classes_file(path) == {0: "nofall", 1: "fall"}


def test_class_map_maps_zero_to_non_fall_and_one_to_fall():
    """The empirically verified mapping: class 0 = no fall, class 1 = fall."""
    assert class_map_from_names({0: "nofall", 1: "fall"}) == {0: 0, 1: 1}


def test_class_map_maps_only_what_classes_txt_declares():
    """ADL clips declare only 'nofall'; nothing is invented for them."""
    assert class_map_from_names({0: "nofall"}) == {0: 0}


def test_class_map_rejects_class_one_frames_in_an_adl_clip(tmp_path: Path):
    """An undeclared class id must fail rather than be guessed as 'fall'."""
    root = build_fake_dataset(tmp_path)
    walk_dir = root / "Subject 2" / "Walk"
    _write_label(walk_dir, "cams200003.txt", 1)
    with pytest.raises(LabelSchemaError, match="not declared in classes.txt"):
        read_clip_annotations(walk_dir, subject=2)


def test_class_map_rejects_unknown_class_name():
    with pytest.raises(LabelSchemaError, match="unknown class name"):
        class_map_from_names({0: "nofall", 1: "sitting"})


def test_class_map_honours_a_reordered_classes_file():
    """The mapping comes from the file, not from a hardcoded index, so a reorder is safe."""
    assert class_map_from_names({0: "fall", 1: "nofall"}) == {0: 1, 1: 0}


def test_frame_ordinal_handles_single_and_double_digit_subjects():
    assert frame_ordinal_from_name("cfs1-00048.txt", subject=1, context="t") == 48
    assert frame_ordinal_from_name("cds5-00220.txt", subject=5, context="t") == 220
    assert frame_ordinal_from_name("cas100064.txt", subject=1, context="t") == 64
    assert frame_ordinal_from_name("cams100243.txt", subject=1, context="t") == 243
    assert frame_ordinal_from_name("sals1000001.txt", subject=10, context="t") == 1
    assert frame_ordinal_from_name("sals1000293.txt", subject=10, context="t") == 293


def test_frame_ordinal_rejects_other_subjects_file():
    with pytest.raises(LabelSchemaError, match="does not belong to subject"):
        frame_ordinal_from_name("cams100001.txt", subject=10, context="t")


# --------------------------------------------------------------------------- #
# annotation reading
# --------------------------------------------------------------------------- #
def test_read_clip_annotations_reports_fall_transition(tmp_path: Path):
    root = build_fake_dataset(tmp_path)
    annotations, stats = read_clip_annotations(
        root / "Subject 1" / "Fall forward", subject=1
    )
    assert sorted(annotations) == list(range(1, 11))
    assert [annotations[i] for i in range(1, 11)] == [0] * 6 + [1] * 4
    assert stats["class_map"] == {0: 0, 1: 1}
    assert stats["annotated_frames"] == 10
    assert stats["empty_label_files"] == 0
    assert stats["last_ordinal"] == 10


def test_read_clip_annotations_treats_empty_file_as_gap(tmp_path: Path):
    root = build_fake_dataset(tmp_path)
    fall_dir = root / "Subject 1" / "Fall forward"
    _write_label(fall_dir, "cfs1-00005.txt", None)
    annotations, stats = read_clip_annotations(fall_dir, subject=1)
    assert 5 not in annotations
    assert stats["empty_label_files"] == 1
    assert stats["empty_frame_ordinals"] == [5]


def test_read_clip_annotations_requires_classes_file(tmp_path: Path):
    directory = tmp_path / "Subject 1" / "Walk"
    directory.mkdir(parents=True)
    (directory / "WalkS1.avi").write_bytes(b"x")
    with pytest.raises(LabelSchemaError, match="classes.txt is missing"):
        read_clip_annotations(directory, subject=1)


def test_read_clip_annotations_rejects_undeclared_class(tmp_path: Path):
    root = build_fake_dataset(tmp_path)
    fall_dir = root / "Subject 1" / "Fall forward"
    _write_label(fall_dir, "cfs1-00003.txt", 7)
    with pytest.raises(LabelSchemaError, match="not declared in classes.txt"):
        read_clip_annotations(fall_dir, subject=1)


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #
def test_align_frame_labels_is_exact_when_every_frame_is_annotated():
    annotations = {i: (1 if i >= 4 else 0) for i in range(1, 7)}
    labels, stats = align_frame_labels(annotations, 6)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert stats["annotated_frames_used"] == 6
    assert stats["carried_forward_frames"] == 0
    assert stats["fall_frames"] == 3
    assert stats["fall_ratio"] == pytest.approx(0.5)


def test_align_frame_labels_carries_last_state_into_trailing_gap():
    """Annotators stop writing files at the end of some clips; the person stays down."""
    annotations = {1: 0, 2: 0, 3: 1, 4: 1}
    labels, stats = align_frame_labels(annotations, 7)
    assert labels.tolist() == [0, 0, 1, 1, 1, 1, 1]
    assert stats["carried_forward_frames"] == 3
    assert stats["fall_frames"] == 5


def test_align_frame_labels_defaults_frames_before_first_annotation_to_zero():
    annotations = {3: 0, 4: 1}
    labels, stats = align_frame_labels(annotations, 5)
    assert labels.tolist() == [0, 0, 0, 1, 1]
    assert stats["leading_default_frames"] == 2


def test_align_frame_labels_rejects_empty_clip():
    with pytest.raises(ValueError, match="must be positive"):
        align_frame_labels({1: 0}, 0)


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def test_parse_subject_dir_accepts_documented_variants():
    assert parse_subject_dir("Subject 1") == 1
    assert parse_subject_dir("Subject1") == 1
    assert parse_subject_dir("Subject_10") == 10
    assert parse_subject_dir("Figure 5") is None


def test_resolve_activity_maps_folder_names_back_to_tokens():
    assert resolve_activity("Fall forward") == "FallForward"
    assert resolve_activity("Fall backwards") == "FallBackwards"
    assert resolve_activity("Fall Right") == "FallRight"
    assert resolve_activity("Pick up object") == "Pickupobject"
    assert resolve_activity("Sit down") == "SitDown"
    assert resolve_activity("Not an activity") is None


def test_activity_sets_are_the_documented_ten():
    assert FALL_ACTIVITIES | ADL_ACTIVITIES == ALL_ACTIVITIES
    assert len(ALL_ACTIVITIES) == 10
    assert "FallForward" in FALL_ACTIVITIES
    assert "Walk" in ADL_ACTIVITIES


def test_discover_clips_builds_subject_groups(tmp_path: Path):
    root = build_fake_dataset(tmp_path)
    clips = discover_clips(root)
    assert len(clips) == 2
    by_activity = {clip.activity: clip for clip in clips}
    fall = by_activity["FallForward"]
    assert fall.subject == 1
    assert fall.group_id == "caucafall_s01"
    assert fall.label == 1
    assert fall.label_name == "fall"
    assert fall.stem == "caucafall_s01__fall_forward"
    walk = by_activity["Walk"]
    assert walk.group_id == "caucafall_s02"
    assert walk.label == 0
    assert walk.label_name == "non_fall"


def test_discover_clips_never_puts_synthetic_in_group_id(tmp_path: Path):
    """Provenance detection keys off this: a real group must not look synthetic."""
    root = build_fake_dataset(tmp_path)
    for clip in discover_clips(root):
        assert "synthetic" not in clip.group_id.lower()
        assert clip.group_id.startswith("caucafall_s")


def test_discover_clips_honours_filters_and_limit(tmp_path: Path):
    root = build_fake_dataset(tmp_path)
    assert len(discover_clips(root, subjects=[1])) == 1
    assert len(discover_clips(root, activities=["Walk"])) == 1
    assert len(discover_clips(root, limit=1)) == 1


def test_discover_clips_rejects_missing_directory(tmp_path: Path):
    with pytest.raises(NotADirectoryError):
        discover_clips(tmp_path / "absent")


def test_discover_clips_rejects_unknown_activity(tmp_path: Path):
    root = build_fake_dataset(tmp_path)
    with pytest.raises(ValueError, match="unknown activities"):
        discover_clips(root, activities=["Teleport"])


# --------------------------------------------------------------------------- #
# extraction and saving
# --------------------------------------------------------------------------- #
def test_extract_clip_produces_aligned_labels(tmp_path: Path, settings: Settings):
    root = build_fake_dataset(tmp_path)
    clip = next(c for c in discover_clips(root) if c.activity == "FallForward")
    sample, stats = extract_clip(clip, estimator=StubEstimator(), settings=settings)

    assert isinstance(sample, PoseSample)
    assert sample.group_id == "caucafall_s01"
    assert sample.label == 1
    assert sample.frame_labels is not None
    assert sample.frame_labels.shape[0] == len(sample)
    assert sample.to_array().shape[1:] == (33, 4)
    # 10 decoded frames, fall from frame 7 onward (ordinals 7..10).
    assert sample.frame_labels.tolist() == [0] * 6 + [1] * 4
    assert stats["pose_detection_rate"] == pytest.approx(1.0)
    assert stats["decoded_frames"] == 10
    assert stats["annotation"]["class_map"] == {0: 0, 1: 1}


def test_extract_clip_keeps_missing_poses_as_zero_rows(tmp_path: Path, settings: Settings):
    """A dropout must not shift the label timeline."""
    root = build_fake_dataset(tmp_path)
    clip = next(c for c in discover_clips(root) if c.activity == "FallForward")
    estimator = StubEstimator(miss_every=3)
    sample, stats = extract_clip(clip, estimator=estimator, settings=settings)

    assert len(sample) == 10, "every decoded frame must survive"
    assert sample.frame_labels.shape[0] == 10
    assert 0 < stats["pose_detected_frames"] < 10
    zero_rows = sum(
        1 for frame in sample.frames if not np.any(frame.landmarks[:, 3])
    )
    assert zero_rows == 10 - stats["pose_detected_frames"]


def test_save_sample_writes_npy_and_sidecar(tmp_path: Path, settings: Settings):
    root = build_fake_dataset(tmp_path)
    clip = next(c for c in discover_clips(root) if c.activity == "FallForward")
    sample, _ = extract_clip(clip, estimator=StubEstimator(), settings=settings)
    out_dir = tmp_path / "processed"
    npy_path = save_sample(sample, clip, out_dir)

    assert npy_path == out_dir / "fall" / "caucafall_s01__fall_forward.npy"
    array = np.load(npy_path)
    assert array.dtype == np.float32
    assert array.shape[1:] == (33, 4)

    sidecar = json.loads(npy_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["label"] == 1
    assert sidecar["group_id"] == "caucafall_s01"
    assert sidecar["activity"] == "FallForward"
    assert sidecar["dataset"] == "CAUCAFall"
    assert sidecar["synthetic"] is False
    assert sidecar["frames"] == array.shape[0]
    assert sidecar["frame_labels"] == [0] * 6 + [1] * 4
    assert sidecar["positive_frames"] == 4
    # Landmarks only: no media files anywhere under the output directory.
    for suffix in (".avi", ".mp4", ".png", ".jpg"):
        assert not list(out_dir.rglob(f"*{suffix}"))


def test_saved_samples_load_through_the_training_loader(tmp_path: Path, settings: Settings):
    """The real contract test: train.py --data must be able to read what we wrote."""
    from ai.preprocessing.pose_preprocessor import PosePreprocessor
    from ai.training.dataset import build_windows, load_npy_samples

    root = build_fake_dataset(tmp_path)
    out_dir = tmp_path / "processed"
    for clip in discover_clips(root):
        sample, _ = extract_clip(clip, estimator=StubEstimator(), settings=settings)
        save_sample(sample, clip, out_dir)

    samples = load_npy_samples(out_dir)
    assert len(samples) == 2
    by_group = {sample.group_id: sample for sample in samples}
    assert set(by_group) == {"caucafall_s01", "caucafall_s02"}
    assert by_group["caucafall_s01"].label == 1
    assert by_group["caucafall_s02"].label == 0
    assert by_group["caucafall_s01"].frame_labels is not None

    dataset = build_windows(
        samples, PosePreprocessor.from_settings(settings), sequence_length=4, stride=2
    )
    assert dataset.feature_dim == 145
    assert dataset.sequence_length == 4
    assert len(dataset) > 0
    # Both classes must be representable, otherwise the smoke fixture is useless.
    assert set(int(v) for v in np.unique(dataset.y)) == {0, 1}


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def test_write_reports_records_counts_and_provenance(tmp_path: Path):
    records = [
        {
            "group_id": "caucafall_s01", "subject": 1, "activity": "FallForward",
            "label": 1, "frames": 10, "fall_frames": 4, "pose_detected_frames": 9,
            "pose_detection_rate": 0.9, "video": "v1.avi", "npy": "n1.npy",
        },
        {
            "group_id": "caucafall_s02", "subject": 2, "activity": "Walk",
            "label": 0, "frames": 8, "fall_frames": 0, "pose_detected_frames": 8,
            "pose_detection_rate": 1.0, "video": "v2.avi", "npy": "n2.npy",
        },
    ]
    out_dir = tmp_path / "processed"
    out_dir.mkdir()
    manifest_path, summary_path = write_reports(
        out_dir=out_dir, records=records, skipped=[{"clip": "x", "reason": "boom"}], elapsed=1.5
    )

    assert manifest_path.is_file()
    header = manifest_path.read_text(encoding="utf-8").splitlines()[0]
    assert "group_id" in header and "fall_frames" in header

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["clips"] == 2
    assert summary["frames"] == 18
    assert summary["fall_frames"] == 4
    assert summary["fall_frame_ratio"] == pytest.approx(4 / 18)
    assert summary["pose_detection_rate"] == pytest.approx(17 / 18)
    assert summary["subject_count"] == 2
    assert summary["fall_clips"] == 1
    assert summary["non_fall_clips"] == 1
    assert summary["label_mapping"] == {
        "0": "nofall (per-frame class id 0)",
        "1": "fall (per-frame class id 1)",
    }
    assert summary["skipped"] == [{"clip": "x", "reason": "boom"}]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_dry_run_reports_without_loading_mediapipe(tmp_path: Path, capsys):
    from scripts.prepare_caucafall import main

    root = build_fake_dataset(tmp_path)
    code = main(["--raw-dir", str(root), "--out-dir", str(tmp_path / "out"), "--dry-run"])
    captured = capsys.readouterr()
    flat = " ".join(captured.out.split())
    assert code == 0
    assert "caucafall_s01/FallForward" in flat
    assert "frames= 10" in flat
    assert "fall= 4" in flat


def test_cli_rejects_missing_raw_dir(tmp_path: Path):
    from scripts.prepare_caucafall import main

    assert main(["--raw-dir", str(tmp_path / "nope"), "--dry-run"]) == 2


def test_frame_ordinal_accepts_stray_trailing_letter():
    """Three v5 files carry a typo letter: sals800096a / res800090a / cams900140w."""
    assert frame_ordinal_from_name("sals800096a.txt", subject=8, context="t") == 96
    assert frame_ordinal_from_name("res800090a.txt", subject=8, context="t") == 90
    assert frame_ordinal_from_name("cams900140w.txt", subject=9, context="t") == 140


def test_read_clip_annotations_reports_anomalous_filenames(tmp_path: Path):
    root = build_fake_dataset(tmp_path)
    walk_dir = root / "Subject 2" / "Walk"
    _write_label(walk_dir, "cams200004a.txt", 0)
    annotations, stats = read_clip_annotations(walk_dir, subject=2)
    assert 4 in annotations
    assert stats["anomalous_filenames"] == ["cams200004a.txt"]


def test_read_clip_annotations_rejects_conflicting_duplicate_frames(tmp_path: Path):
    root = build_fake_dataset(tmp_path)
    fall_dir = root / "Subject 1" / "Fall forward"
    _write_label(fall_dir, "cfs1-00002a.txt", 1)  # same ordinal as cfs1-00002.txt (class 0)
    with pytest.raises(LabelSchemaError, match="disagree for frame 2"):
        read_clip_annotations(fall_dir, subject=1)
