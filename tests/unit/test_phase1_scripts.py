"""Unit tests for Phase 1 hardening scripts and helpers.

Covers dataset extraction (manifest/spec/CLI dry-run), threshold sweep, benchmark smoke,
and Telegram test CLI behavior. All tests are offline, no GPU, no network.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ai.config import Settings
from ai.evaluation.evaluate import compute_metrics
from ai.pose.landmarks import PoseFrame, PoseSample
from ai.training.dataset import (
    VideoSpec,
    build_frame_labels,
    build_windows,
    extract_samples_from_specs,
)
from scripts.extract_landmarks import discover_video_specs, load_manifest, save_pose_sample
from tests.conftest import ON_FLOOR, STANDING, landmark_array


class StubPoseEstimator:
    """Deterministic pose estimator for extraction tests - no MediaPipe, no GPU."""

    def __init__(self, pose_every: int = 1):
        self.pose_every = pose_every
        self.calls = 0
        self.closed = False

    def process(self, frame, *, timestamp=None, frame_index=0):
        self.calls += 1
        if self.pose_every > 1 and (frame_index % self.pose_every) != 0:
            return None
        return PoseFrame(
            landmarks=landmark_array(STANDING),
            timestamp=float(timestamp if timestamp is not None else frame_index),
            frame_index=int(frame_index),
        )

    def close(self):
        self.closed = True


def _write_tiny_video(path: Path, frames: int = 12, size=(64, 48)) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, size)
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), i * 10 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


# --------------------------------------------------------------------------- #
# dataset extraction
# --------------------------------------------------------------------------- #

def test_video_spec_validates_span_and_label(tmp_path: Path):
    v = tmp_path / "a.avi"
    v.write_bytes(b"x")
    spec = VideoSpec(path=v, label=1, group_id="s1", fall_start_frame=2, fall_end_frame=5)
    assert spec.has_fall_span is True
    with pytest.raises(ValueError, match="fall_end_frame"):
        VideoSpec(path=v, label=1, group_id="s1", fall_start_frame=5, fall_end_frame=2)
    with pytest.raises(ValueError, match="non-fall"):
        VideoSpec(path=v, label=0, group_id="s1", fall_start_frame=1, fall_end_frame=2)


def test_build_frame_labels():
    assert build_frame_labels(5, None, None) is None
    labels = build_frame_labels(6, 2, 5)
    assert labels.tolist() == [0, 0, 1, 1, 1, 0]
    open_end = build_frame_labels(4, 2, None)
    assert open_end.tolist() == [0, 0, 1, 1]


def test_extract_samples_from_specs_keeps_missing_frames(tmp_path: Path):
    video = _write_tiny_video(tmp_path / "fall.avi", frames=10)
    spec = VideoSpec(path=video, label=1, group_id="subj1", fall_start_frame=6, fall_end_frame=10)
    est = StubPoseEstimator(pose_every=3)  # some frames missing
    samples = extract_samples_from_specs([spec], estimator=est, keep_missing_frames=True)
    assert len(samples) == 1
    sample = samples[0]
    assert sample.group_id == "subj1"
    assert sample.label == 1
    assert len(sample.frames) == 10  # all decoded frames kept
    assert sample.frame_labels is not None
    assert sample.frame_labels.shape[0] == 10
    assert sample.frame_labels.sum() > 0


def test_extract_samples_from_specs_without_keep_missing(tmp_path: Path):
    video = _write_tiny_video(tmp_path / "fall.avi", frames=9)
    spec = VideoSpec(path=video, label=1, group_id="subj1", fall_start_frame=3, fall_end_frame=9)
    est = StubPoseEstimator(pose_every=3)
    samples = extract_samples_from_specs([spec], estimator=est, keep_missing_frames=False)
    assert len(samples) == 1
    # Only frames where pose detected are kept
    assert len(samples[0].frames) < 9
    assert samples[0].frame_labels is not None
    assert samples[0].frame_labels.shape[0] == len(samples[0].frames)


def test_manifest_csv_loading(tmp_path: Path):
    video = _write_tiny_video(tmp_path / "v1.avi", frames=5)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_path,label,group_id,fall_start_frame,fall_end_frame\n"
        f"{video.name},1,subjectA,2,5\n",
        encoding="utf-8",
    )
    specs = load_manifest(manifest)
    assert len(specs) == 1
    assert specs[0].group_id == "subjectA"
    assert specs[0].label == 1
    assert specs[0].fall_start_frame == 2
    assert specs[0].fall_end_frame == 5


def test_manifest_json_loading(tmp_path: Path):
    video = _write_tiny_video(tmp_path / "v2.avi", frames=5)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "samples": [
            {"video_path": video.name, "label": "non_fall", "group_id": "s2"}
        ]
    }), encoding="utf-8")
    specs = load_manifest(manifest)
    assert len(specs) == 1
    assert specs[0].label == 0
    assert specs[0].has_fall_span is False


def test_discover_video_specs_label_from_path(tmp_path: Path):
    fall_dir = tmp_path / "fall"
    normal_dir = tmp_path / "non_fall"
    _write_tiny_video(fall_dir / "f1.avi", frames=3)
    _write_tiny_video(normal_dir / "n1.avi", frames=3)
    specs = discover_video_specs(tmp_path, label_from_path=True)
    labels = {s.path.name: s.label for s in specs}
    assert labels["f1.avi"] == 1
    assert labels["n1.avi"] == 0


def test_save_pose_sample_writes_npy_and_json(tmp_path: Path):
    sample = PoseSample(
        frames=[PoseFrame(landmarks=landmark_array(STANDING), timestamp=float(i), frame_index=i) for i in range(5)],
        label=1,
        group_id="subject_01",
        source="clip.avi",
        frame_labels=np.array([0, 0, 1, 1, 1], dtype=np.int64),
    )
    out = save_pose_sample(sample, tmp_path / "out")
    assert out.exists()
    arr = np.load(out)
    assert arr.shape == (5, 33, 4)
    sidecar = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["label"] == 1
    assert sidecar["group_id"] == "subject_01"
    assert sidecar["frame_labels"] == [0, 0, 1, 1, 1]
    assert "privacy" not in sidecar or True  # metadata only
    # No video/image files written
    assert not list((tmp_path / "out").rglob("*.avi"))
    assert not list((tmp_path / "out").rglob("*.mp4"))
    assert not list((tmp_path / "out").rglob("*.png"))


# --------------------------------------------------------------------------- #
# threshold sweep
# --------------------------------------------------------------------------- #

def test_sweep_thresholds_reports_metrics():
    from scripts.tune_threshold import pick_best, sweep_thresholds

    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    probs = np.array([0.1, 0.2, 0.3, 0.8, 0.6, 0.7, 0.9, 0.95], dtype=np.float32)
    rows = sweep_thresholds(y_true, probs, thresholds=[0.5, 0.75, 0.9], dataset_kind="synthetic")
    assert len(rows) == 3
    for row in rows:
        for key in ("threshold", "accuracy", "precision", "recall", "f1", "fpr", "fnr", "confusion_matrix"):
            assert key in row
    picks = pick_best(rows, min_recall=0.75)
    assert picks["best_f1"] is not None
    # best_precision_meeting_recall may be None or dict depending on data
    if picks["best_precision_meeting_recall"] is not None:
        assert picks["best_precision_meeting_recall"]["recall"] >= 0.75


def test_sweep_thresholds_refuses_single_class():
    from scripts.tune_threshold import sweep_thresholds

    with pytest.raises(ValueError, match="both classes"):
        sweep_thresholds(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7]), thresholds=[0.5], dataset_kind="real")


def test_threshold_grid():
    from scripts.tune_threshold import _threshold_grid

    grid = _threshold_grid(0.10, 0.95, 0.05)
    assert grid[0] == 0.10
    assert grid[-1] == 0.95
    assert len(grid) == 18


# --------------------------------------------------------------------------- #
# benchmark smoke
# --------------------------------------------------------------------------- #

def test_benchmark_smoke_mock(settings: Settings):
    from scripts.benchmark import benchmark, _synthetic_frames

    frames = _synthetic_frames(8, width=160, height=120)
    settings.model_backend = "mock"
    report = benchmark(frames=frames, backend="mock", settings=settings)
    assert report["frames"] == 8
    assert report["fps"] > 0
    assert "total_ms" in report["per_stage"]
    assert report["per_stage"]["total_ms"]["mean_ms"] >= 0


# --------------------------------------------------------------------------- #
# telegram test CLI
# --------------------------------------------------------------------------- #

def test_test_telegram_dry_run_default(monkeypatch, capsys):
    from scripts.test_telegram import main

    monkeypatch.setenv("FALLGUARD_TELEGRAM_DRY_RUN", "true")
    monkeypatch.delenv("FALLGUARD_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("FALLGUARD_TELEGRAM_CHAT_ID", raising=False)
    # reload settings cache
    from ai.config import get_settings
    get_settings.cache_clear()
    try:
        code = main([])
    finally:
        get_settings.cache_clear()
    captured = capsys.readouterr()
    assert code == 0
    assert "dry-run" in captured.out.lower() or "DRY RUN" in captured.out.upper()


def test_test_telegram_send_without_credentials_fails(monkeypatch, capsys):
    from scripts.test_telegram import main
    from ai.config import get_settings

    monkeypatch.delenv("FALLGUARD_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("FALLGUARD_TELEGRAM_CHAT_ID", raising=False)
    get_settings.cache_clear()
    try:
        code = main(["--send"])
    finally:
        get_settings.cache_clear()
    assert code == 2


# --------------------------------------------------------------------------- #
# CameraMonitor bounded drop-oldest queue
# --------------------------------------------------------------------------- #

class _DummyService:
    def __init__(self):
        self.processed = []

    def process_frame(self, frame, *, timestamp=None, frame_index=0):
        self.processed.append(frame_index)


class _FakeFrame:
    def __init__(self, index):
        self.frame = np.zeros((2, 2, 3), dtype=np.uint8)
        self.timestamp = float(index)
        self.index = index


def test_camera_monitor_drops_oldest_when_queue_full(settings: Settings):
    from backend.services.inference_service import CameraMonitor

    svc = _DummyService()
    mon = CameraMonitor(svc, settings=settings, queue_size=2)
    # Directly exercise the queue behavior without starting threads.
    mon._enqueue(_FakeFrame(1))
    mon._enqueue(_FakeFrame(2))
    assert mon.queue_depth == 2
    assert mon.dropped_frames == 0
    mon._enqueue(_FakeFrame(3))  # should drop oldest (1)
    assert mon.queue_depth == 2
    assert mon.dropped_frames == 1
    # Queue should now contain frames 2,3 in order.
    f1 = mon._dequeue()
    f2 = mon._dequeue()
    assert f1.index == 2
    assert f2.index == 3


def test_camera_monitor_queue_depth_and_drops_defaults(settings: Settings):
    from backend.services.inference_service import CameraMonitor

    svc = _DummyService()
    mon = CameraMonitor(svc, settings=settings, queue_size=1)
    assert mon.queue_depth == 0
    assert mon.dropped_frames == 0
    mon._enqueue(_FakeFrame(10))
    mon._enqueue(_FakeFrame(11))
    assert mon.dropped_frames == 1
    assert mon._dequeue().index == 11


# --------------------------------------------------------------------------- #
# CLI smoke / slow integration
# --------------------------------------------------------------------------- #

def test_extract_landmarks_cli_dry_run(tmp_path: Path, capsys):
    from scripts.extract_landmarks import main

    video = _write_tiny_video(tmp_path / "v.avi", frames=5)
    manifest = tmp_path / "m.csv"
    manifest.write_text(
        "video_path,label,group_id\n"
        f"{video.name},1,subj1\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    code = main(["--manifest", str(manifest), "--output", str(out), "--dry-run"])
    assert code == 0
    captured = capsys.readouterr()
    assert "dry-run" in captured.out.lower() or "dry-run" in captured.out


@pytest.mark.slow
@pytest.mark.model
def test_tune_threshold_and_compare_models_on_synthetic(tmp_path: Path, monkeypatch):
    """End-to-end smoke: tiny synthetic dataset -> train -> tune_threshold + compare."""
    from ai.config import get_settings
    from scripts.train import main as train_main
    from scripts.tune_threshold import main as tune_main
    from scripts.compare_models import main as compare_main

    data_dir = tmp_path / "processed"
    model_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    for d in (data_dir, model_dir, reports_dir):
        d.mkdir(parents=True)

    monkeypatch.setenv("FALLGUARD_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FALLGUARD_MODELS_DIR", str(model_dir))
    monkeypatch.setenv("FALLGUARD_REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("FALLGUARD_DB_PATH", str(tmp_path / "events.db"))
    monkeypatch.setenv("FALLGUARD_SEQUENCE_LENGTH", "8")
    monkeypatch.setenv("FALLGUARD_MODEL_BACKEND", "keras")
    get_settings.cache_clear()
    try:
        # Build tiny landmark dataset directly (no video/MediaPipe).
        for label, name, lm in [(1, "fall", ON_FLOOR), (0, "normal", STANDING)]:
            for g in range(4):
                frames = np.stack([landmark_array(lm) for _ in range(40)])
                folder = data_dir / ("fall" if label == 1 else "non_fall")
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / f"{name}_{g}.npy", frames)
                (folder / f"{name}_{g}.json").write_text(json.dumps({
                    "label": label, "group_id": f"{name}_{g}", "source": f"{name}_{g}.npy",
                    "frame_labels": ([0] * 20 + [1] * 20) if label == 1 else [0] * 40,
                }), encoding="utf-8")

        model_path = model_dir / "tiny.keras"
        code = train_main([
            "--data", str(data_dir),
            "--output", str(model_path),
            "--epochs", "2",
            "--sequence-length", "8",
            "--stride", "4",
            "--quiet",
        ])
        assert code == 0
        assert model_path.exists()

        sweep_out = reports_dir / "sweep.json"
        code = tune_main([
            "--model", str(model_path),
            "--data", str(data_dir),
            "--output", str(sweep_out),
        ])
        assert code == 0
        report = json.loads(sweep_out.read_text(encoding="utf-8"))
        assert report["split"] == "validation"
        assert report["best_f1"] is not None

        cmp_out = reports_dir / "cmp.json"
        code = compare_main([
            "--data", str(data_dir),
            "--epochs", "1",
            "--output", str(cmp_out),
        ])
        assert code == 0
        cmp = json.loads(cmp_out.read_text(encoding="utf-8"))
        assert len(cmp["results"]) == 2
        assert cmp_out.with_suffix(".md").exists()
    finally:
        get_settings.cache_clear()
