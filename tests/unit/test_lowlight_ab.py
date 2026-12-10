"""Unit tests for the low-light A/B benchmark helpers."""

from __future__ import annotations

from pathlib import Path

from scripts.ab_low_light import _aggregate, _percentile, discover_clips, render_markdown


def _row(subject: int, frames: int, off: int, on: int, latency_off: float,
         latency_on: float, enhanced: int = 0) -> dict:
    return {
        "subject": subject,
        "subject_id": f"caucafall_s{subject:02d}",
        "lighting": "0 lux (dark)",
        "video": f"Subject {subject}/Fall/FallS{subject}.avi",
        "activity": "Fall",
        "frames": frames,
        "mean_luminance": 10.0,
        "dark_frame_share": 1.0,
        "frames_enhanced": enhanced,
        "enhanced_share": enhanced / frames if frames else 0.0,
        "off": {"detected": off, "detection_rate": off / frames,
                "latency_ms_mean": latency_off, "latency_ms_p95": latency_off},
        "on": {"detected": on, "detection_rate": on / frames,
               "latency_ms_mean": latency_on, "latency_ms_p95": latency_on},
        "detection_rate_delta": (on - off) / frames,
        "latency_ms_delta_mean": latency_on - latency_off,
    }


def test_percentile_handles_empty_and_ordered_values():
    assert _percentile([], 0.95) == 0.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 1.0) == 4.0


def test_aggregate_sums_frames_and_detections():
    rows = [_row(6, 100, 40, 60, 20.0, 22.0, 100),
            _row(8, 100, 50, 70, 20.0, 22.0, 100)]
    summary = _aggregate(rows)
    assert summary["clips"] == 2
    assert summary["frames"] == 200
    assert summary["off_detection_rate"] == 0.45
    assert summary["on_detection_rate"] == 0.65
    assert summary["detection_rate_delta"] == 0.20
    assert summary["latency_ms_delta_mean"] == 2.0


def test_discover_clips_finds_avi_files_per_subject(tmp_path: Path):
    for subject in (6, 8):
        directory = tmp_path / f"Subject {subject}" / "Fall"
        directory.mkdir(parents=True)
        (directory / f"FallS{subject}.avi").write_bytes(b"x")
    clips = discover_clips(tmp_path, [6, 8, 99])
    assert len(clips) == 2
    assert {subject for subject, _ in clips} == {6, 8}


def test_render_markdown_includes_the_verdict_and_tables():
    rows = [_row(6, 100, 40, 60, 20.0, 22.0, 100)]
    report = {
        "config": {"threshold": 60.0, "max_frames": None},
        "summary": {"dark_rooms": _aggregate(rows)},
        "clips": rows,
        "verdict": "Worth enabling.",
    }
    markdown = render_markdown(report)
    assert "Low-light enhancement" in markdown
    assert "dark_rooms" in markdown
    assert "Worth enabling." in markdown
    assert "caucafall_s06" in markdown
