"""Unit tests for the UR Fall annotation parser and sample builder.

Fixtures reproduce the *verified* real schema (2026-11-29): the CSVs have no header and
each row is ``sequence, frame, label, +8 sensor floats`` with ``label`` in ``{-1, 0, 1}``.
No network, no video decoding and no MediaPipe asset are needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ai.pose.landmarks import PoseFrame, PoseSample
from scripts.prepare_urfall import (
    UrFallSchemaError,
    align_frame_labels,
    discover_sequences,
    group_id_for,
    load_annotations,
    parse_annotation_csv,
    save_sample,
)

ROW = "fall-01,{frame},{label},3.1,2.9,0.55,126.0,1.03,1899.5,1055.9,0.047"


def _write_csv(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def test_parser_reads_the_real_headerless_schema(tmp_path: Path):
    path = _write_csv(
        tmp_path / "falls.csv",
        [ROW.format(frame=1, label=-1), ROW.format(frame=2, label=0), ROW.format(frame=3, label=1)],
    )
    parsed = parse_annotation_csv(path)
    assert parsed == {"fall-01": {1: -1, 2: 0, 3: 1}}


def test_parser_ignores_blank_lines(tmp_path: Path):
    path = _write_csv(tmp_path / "falls.csv", ["", ROW.format(frame=1, label=-1), "   "])
    assert parse_annotation_csv(path) == {"fall-01": {1: -1}}


def test_parser_rejects_a_short_row(tmp_path: Path):
    path = _write_csv(tmp_path / "bad.csv", ["fall-01,1,-1,3.1,2.9"])
    with pytest.raises(UrFallSchemaError, match="columns"):
        parse_annotation_csv(path)


def test_parser_rejects_an_unknown_label(tmp_path: Path):
    path = _write_csv(tmp_path / "bad.csv", [ROW.format(frame=1, label=2)])
    with pytest.raises(UrFallSchemaError, match="label must be"):
        parse_annotation_csv(path)


def test_parser_rejects_a_non_numeric_sensor_column(tmp_path: Path):
    path = _write_csv(
        tmp_path / "bad.csv",
        ["fall-01,1,-1,3.1,2.9,0.55,126.0,1.03,1899.5,1055.9,not-a-number"],
    )
    with pytest.raises(UrFallSchemaError, match="non-numeric"):
        parse_annotation_csv(path)


def test_parser_rejects_frame_zero(tmp_path: Path):
    path = _write_csv(tmp_path / "bad.csv", [ROW.format(frame=0, label=-1)])
    with pytest.raises(UrFallSchemaError, match="frame must be"):
        parse_annotation_csv(path)


def test_parser_reports_a_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        parse_annotation_csv(tmp_path / "missing.csv")


def test_load_annotations_merges_both_files(tmp_path: Path):
    _write_csv(tmp_path / "urfall-cam0-falls.csv", [ROW.format(frame=1, label=1)])
    _write_csv(
        tmp_path / "urfall-cam0-adls.csv",
        ["adl-01,1,-1,1,2,3,4,5,6,7,8"],
    )
    merged = load_annotations(tmp_path)
    assert set(merged) == {"fall-01", "adl-01"}


def test_load_annotations_rejects_a_duplicate_sequence(tmp_path: Path):
    row = "fall-01,1,-1,1,2,3,4,5,6,7,8"
    _write_csv(tmp_path / "urfall-cam0-falls.csv", [row])
    _write_csv(tmp_path / "urfall-cam0-adls.csv", [row])
    with pytest.raises(UrFallSchemaError, match="more than one CSV"):
        load_annotations(tmp_path)


# --------------------------------------------------------------------------- #
# label alignment
# --------------------------------------------------------------------------- #
def test_alignment_carries_the_last_label_forward():
    binary, raw, stats = align_frame_labels(
        {1: -1, 3: 1}, 4, positive_labels={0, 1}, is_adl=False
    )
    assert raw.tolist() == [-1, -1, 1, 1]
    assert binary.tolist() == [0, 0, 1, 1]
    assert stats["annotated_frames_used"] == 2
    assert stats["carried_forward_frames"] == 1


def test_alignment_treats_falling_and_lying_as_positive():
    binary, _, stats = align_frame_labels(
        {1: -1, 2: 0, 3: 1}, 3, positive_labels={0, 1}, is_adl=False
    )
    assert binary.tolist() == [0, 1, 1]
    assert stats["binary_positive_frames"] == 2


def test_alignment_supports_the_lying_only_policy():
    binary, _, stats = align_frame_labels(
        {1: -1, 2: 0, 3: 1}, 3, positive_labels={1}, is_adl=False
    )
    assert binary.tolist() == [0, 0, 1]
    assert stats["positive_labels"] == [1]


def test_adl_sequences_are_always_negative_even_when_lying():
    binary, raw, stats = align_frame_labels(
        {1: -1, 2: 1, 3: 0}, 3, positive_labels={0, 1}, is_adl=True
    )
    assert raw.tolist() == [-1, 1, 0]
    assert binary.tolist() == [0, 0, 0]
    assert stats["adl_forced_negative"] is True


def test_alignment_rejects_a_zero_length_sequence():
    with pytest.raises(ValueError):
        align_frame_labels({1: -1}, 0, positive_labels={0, 1}, is_adl=False)


# --------------------------------------------------------------------------- #
# discovery and naming
# --------------------------------------------------------------------------- #
def test_group_ids_are_distinct_and_never_synthetic():
    assert group_id_for("fall-01") == "urfall_fall_01"
    assert group_id_for("adl-40") == "urfall_adl_40"
    assert "synthetic" not in group_id_for("fall-30")


def test_discover_sequences_matches_only_camera_zero_videos(tmp_path: Path):
    for name in ("fall-01-cam0.mp4", "fall-02-cam0.mp4", "adl-01-cam0.mp4",
                 "fall-01-cam1.mp4", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    found = discover_sequences(tmp_path)
    assert [item.sequence for item in found] == ["adl-01", "fall-01", "fall-02"]
    assert {item.label for item in found if item.is_adl} == {0}
    assert {item.label for item in found if not item.is_adl} == {1}


def test_discover_sequences_honours_the_limit(tmp_path: Path):
    for name in ("fall-01-cam0.mp4", "fall-02-cam0.mp4", "adl-01-cam0.mp4"):
        (tmp_path / name).write_bytes(b"x")
    assert len(discover_sequences(tmp_path, limit=2)) == 2


def test_discover_sequences_errors_when_nothing_matches(tmp_path: Path):
    (tmp_path / "random.mp4").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="No UR Fall"):
        discover_sequences(tmp_path)


# --------------------------------------------------------------------------- #
# sidecar
# --------------------------------------------------------------------------- #
def test_save_sample_writes_landmarks_and_raw_labels(tmp_path: Path):
    frames = [
        PoseFrame(landmarks=np.full((33, 4), 0.5, dtype=np.float32), timestamp=0.0),
        PoseFrame(landmarks=np.full((33, 4), 0.6, dtype=np.float32), timestamp=1 / 30),
    ]
    sample = PoseSample(
        frames=frames, label=1, group_id="urfall_fall_01",
        source="UR Fall/fall-01-cam0.mp4", frame_labels=np.array([0, 1]),
    )
    item = discover_sequences(_make_dir_with(tmp_path, "fall-01-cam0.mp4"))[0]
    stats = {
        "raw_labels": np.array([-1, 1]),
        "pose_detected_frames": 2,
        "pose_detection_rate": 1.0,
        "decoded_frames": 2,
        "alignment": {"binary_positive_frames": 1},
    }
    npy_path = save_sample(sample, item, stats, tmp_path / "out", positive_labels={0, 1})

    assert npy_path.is_file()
    assert np.load(npy_path).shape == (2, 33, 4)
    sidecar = json.loads(npy_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["group_id"] == "urfall_fall_01"
    assert sidecar["dataset_role"] == "external_test"
    assert sidecar["synthetic"] is False
    assert sidecar["frame_labels"] == [0, 1]
    assert sidecar["raw_frame_labels"] == [-1, 1]
    assert sidecar["positive_label_ids"] == [0, 1]


def _make_dir_with(root: Path, name: str) -> Path:
    directory = root / "raw"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_bytes(b"x")
    return directory
