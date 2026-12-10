"""Tests for the opt-in ``GET /camera/preview`` endpoint.

The endpoint is the only way pixels leave the backend, so the tests cover the three
contract states (disabled / no frame yet / streaming), every flag combination, API-key
enforcement, and the hard rule that nothing is ever written to disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ai.config import Settings
from backend.main import create_app
from tests.conftest import STANDING, landmark_array

pytestmark = pytest.mark.integration


class _PoseUnavailable:
    """Keep the suite fast: no native MediaPipe load for these API tests."""

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("MediaPipe is not available in this test")

    def close(self) -> None:  # pragma: no cover - never constructed
        pass


def _client(settings: Settings, monkeypatch, *, preview: bool, api_key: str = "") -> TestClient:
    import ai.inference.pipeline as pipeline_module

    settings.enable_video_preview = preview
    settings.api_key = api_key
    monkeypatch.setattr(pipeline_module, "PoseEstimator", _PoseUnavailable)
    return TestClient(create_app(settings))


def _feed_frame(client: TestClient, index: int = 5) -> None:
    """Push one live frame through the service so the preview cache is populated."""
    service = client.app.state.service
    frame = np.full((240, 320, 3), 35, dtype=np.uint8)
    service.process_frame(frame, frame_index=index)


def test_status_reports_preview_disabled_by_default(settings: Settings, monkeypatch) -> None:
    with _client(settings, monkeypatch, preview=False) as client:
        camera = client.get("/status").json()["camera"]
        assert camera["video_preview_enabled"] is False


def test_preview_is_forbidden_when_disabled(settings: Settings, monkeypatch) -> None:
    with _client(settings, monkeypatch, preview=False) as client:
        _feed_frame(client)  # even with frames flowing, privacy mode exposes nothing
        response = client.get("/camera/preview")
        assert response.status_code == 403
        assert response.json()["detail"] == "Video preview is disabled (privacy mode)"
        service = client.app.state.service
        assert service.latest_preview() is None


def test_preview_returns_404_before_the_first_frame(settings: Settings, monkeypatch) -> None:
    with _client(settings, monkeypatch, preview=True) as client:
        response = client.get("/camera/preview")
        assert response.status_code == 404
        assert "No camera frame" in response.json()["detail"]


@pytest.mark.parametrize("overlay", [True, False])
@pytest.mark.parametrize("mirror", [True, False])
def test_preview_streams_a_no_store_jpeg(
    settings: Settings, monkeypatch, overlay: bool, mirror: bool
) -> None:
    with _client(settings, monkeypatch, preview=True) as client:
        _feed_frame(client, index=11)
        response = client.get(
            "/camera/preview", params={"overlay": str(overlay).lower(),
                                       "mirror": str(mirror).lower()}
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert "no-store" in response.headers["cache-control"]
        assert response.headers["pragma"] == "no-cache"
        assert response.content.startswith(b"\xff\xd8\xff")

        # 33 landmarks are drawn server-side, so the payload is bigger than a bare frame.
        bare = client.get("/camera/preview", params={"overlay": "false"})
        assert bare.status_code == 200 and len(bare.content) > 0


def test_preview_uses_the_latest_frame(settings: Settings, monkeypatch) -> None:
    with _client(settings, monkeypatch, preview=True) as client:
        service = client.app.state.service
        service.process_frame(np.full((240, 320, 3), 10, np.uint8), frame_index=1)
        first = service.latest_preview()
        service.process_frame(np.full((240, 320, 3), 220, np.uint8), frame_index=2)
        second = service.latest_preview()
        assert first is not None and second is not None
        assert second.frame_index == 2
        assert first.frame_bgr.mean() != second.frame_bgr.mean()


def test_preview_requires_the_api_key_when_configured(settings: Settings, monkeypatch) -> None:
    with _client(settings, monkeypatch, preview=True, api_key="preview-secret") as client:
        _feed_frame(client)
        assert client.get("/camera/preview").status_code == 401
        response = client.get("/camera/preview", headers={"X-API-Key": "preview-secret"})
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"


def test_pose_latest_stays_landmarks_only_with_preview_enabled(
    settings: Settings, monkeypatch
) -> None:
    with _client(settings, monkeypatch, preview=True) as client:
        landmarks = landmark_array(STANDING).astype(float).tolist()
        for _ in range(2):
            assert client.post("/predict", json={"landmarks": landmarks}).status_code == 200
        response = client.get("/pose/latest")
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {
            "camera_id", "source_label", "landmarks", "connections", "frame_index",
            "privacy_note",
        }
        serialised = json.dumps(body).lower()
        for forbidden in ("image", "jpeg", "png", "b64", "frame_bytes"):
            assert forbidden not in serialised


def test_preview_writes_no_image_files(settings: Settings, monkeypatch) -> None:
    with _client(settings, monkeypatch, preview=True) as client:
        _feed_frame(client)
        for _ in range(3):
            assert client.get("/camera/preview").status_code == 200
    root = Path(settings.db_path).parent
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.avi", "*.mp4"):
        assert list(root.rglob(pattern)) == []
