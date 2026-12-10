"""Unit tests for the CAUCAFall downloader.

The network is never touched: the Mendeley metadata is replaced by a hand-written fixture
that mirrors the real API shape (a flat file list keyed by ``folder_id``).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.download_caucafall import (
    ACTIVITY_FOLDERS,
    DATASET_VERSION,
    FALL_ACTIVITIES,
    build_plan,
    folder_layout,
    parse_clip_name,
)


def _file(name: str, folder: str, *, size: int = 100, fid: str | None = None) -> dict:
    return {
        "filename": name,
        "id": fid or f"id-{folder}-{name}",
        "folder_id": folder,
        "size": size,
        "content_details": {
            "download_url": f"https://example.invalid/{folder}/{name}",
            "sha256_hash": "deadbeef",
        },
    }


def _metadata() -> dict:
    return {
        "version": DATASET_VERSION,
        "files": [
            # A root-level documentation file: no folder_id, must be ignored.
            {"filename": "Dataset details.xlsx", "id": "doc", "size": 10, "content_details": {}},
            # One fall clip.
            _file("FallForwardS1.avi", "f1", size=1000),
            _file("cfs1-00001.txt", "f1", size=38),
            _file("cfs1-00002.txt", "f1", size=38),
            _file("classes.txt", "f1", size=14),
            _file("cfs1-00001.png", "f1", size=400_000),
            # One ADL clip.
            _file("WalkS2.avi", "f2", size=900),
            _file("cams200001.txt", "f2", size=38),
            _file("classes.txt", "f2", size=8),
            # A folder with a duplicate .avi: must be skipped, not guessed at.
            _file("HopS3.avi", "f3"),
            _file("HopS3-copy.avi", "f3"),
            _file("sals300001.txt", "f3"),
        ],
    }


# --------------------------------------------------------------------------- #
# filename parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name,activity,subject",
    [
        ("FallBackwardsS1.avi", "FallBackwards", 1),
        ("FallForwardS10.avi", "FallForward", 10),
        ("FallLeftS2.avi", "FallLeft", 2),
        ("FallRightS5.avi", "FallRight", 5),
        ("FallSittingS9.avi", "FallSitting", 9),
        ("HopS4.avi", "Hop", 4),
        ("KneelS7.avi", "Kneel", 7),
        ("PickupobjectS6.avi", "Pickupobject", 6),
        ("SitDownS3.avi", "SitDown", 3),
        ("WalkS8.avi", "Walk", 8),
    ],
)
def test_parse_clip_name_covers_all_ten_activities(name, activity, subject):
    assert parse_clip_name(name) == (activity, subject)


def test_parse_clip_name_rejects_unknown_activity():
    with pytest.raises(ValueError, match="unknown activity"):
        parse_clip_name("TeleportS1.avi")


def test_parse_clip_name_rejects_garbage():
    with pytest.raises(ValueError):
        parse_clip_name("novideo.mp4")


def test_folder_layout_matches_the_dataset_authors_tree():
    assert folder_layout("FallForwardS3.avi") == Path("Subject 3") / "Fall forward"
    assert folder_layout("WalkS10.avi") == Path("Subject 10") / "Walk"
    assert folder_layout("FallRightS5.avi") == Path("Subject 5") / "Fall Right"
    assert folder_layout("PickupobjectS1.avi") == Path("Subject 1") / "Pick up object"


def test_every_activity_has_a_folder_name():
    assert set(ACTIVITY_FOLDERS) == {
        "FallBackwards", "FallForward", "FallLeft", "FallRight", "FallSitting",
        "Hop", "Kneel", "Pickupobject", "SitDown", "Walk",
    }
    assert len(FALL_ACTIVITIES) == 5


# --------------------------------------------------------------------------- #
# plan building
# --------------------------------------------------------------------------- #
def test_build_plan_defaults_to_clips_and_labels_only():
    plan = build_plan(_metadata())
    suffixes = {Path(item["filename"]).suffix for item in plan}
    assert suffixes == {".avi", ".txt"}
    # The 400 kB PNG is excluded by default: that is the whole point of the filter.
    assert not any(item["filename"].endswith(".png") for item in plan)
    assert len(plan) == 7


def test_build_plan_skips_ambiguous_folders():
    plan = build_plan(_metadata())
    assert not any(item["folder_id"] == "f3" for item in plan)


def test_build_plan_ignores_root_documents():
    plan = build_plan(_metadata())
    assert not any(item["filename"] == "Dataset details.xlsx" for item in plan)


def test_build_plan_maps_local_paths_into_the_subject_tree():
    plan = build_plan(_metadata())
    avi = next(item for item in plan if item["filename"] == "FallForwardS1.avi")
    assert avi["relative_path"] == str(Path("Subject 1") / "Fall forward" / "FallForwardS1.avi")
    assert avi["subject"] == 1
    assert avi["activity"] == "FallForward"
    assert avi["is_fall_activity"] is True
    walk = next(item for item in plan if item["filename"] == "WalkS2.avi")
    assert walk["relative_path"] == str(Path("Subject 2") / "Walk" / "WalkS2.avi")
    assert walk["is_fall_activity"] is False


def test_build_plan_carries_download_url_and_size():
    plan = build_plan(_metadata())
    for item in plan:
        assert item["download_url"].startswith("https://")
        assert item["size"] > 0


def test_build_plan_can_include_frames():
    plan = build_plan(_metadata(), include_frames=True)
    assert any(item["filename"].endswith(".png") for item in plan)


def test_build_plan_honours_subject_and_activity_filters():
    assert len(build_plan(_metadata(), only_subjects=[1])) == 4
    assert len(build_plan(_metadata(), only_activities=["Walk"])) == 3
    limited = build_plan(_metadata(), limit_clips=1)
    assert {item["folder_id"] for item in limited} == {"f1"}
    assert len(limited) == 4


def test_build_plan_rejects_an_empty_result():
    with pytest.raises(RuntimeError, match="plan is empty"):
        build_plan(_metadata(), only_subjects=[99])
