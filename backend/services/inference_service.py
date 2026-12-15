"""Application service layer.

:class:`InferenceService` is the single place where the AI pipeline, the event store and
the alert channel are combined. Both the API routes and the optional camera monitor thread
call into it, so "confirm an event" always means the same sequence of operations:

    1. the detector confirms a fall
    2. the event is **persisted first**
    3. the alert is attempted, and its outcome is recorded on the event

Persisting before alerting is deliberate: a Telegram outage can delay a notification but
must never lose the event.
"""

from __future__ import annotations

import threading
import time
from pathlib import PurePath
from typing import Any, Callable

import numpy as np
import cv2

from ai.config import Settings, get_settings
from ai.inference.fall_detector import EventStatus, FallEvent
from ai.inference.pipeline import FallDetectionPipeline, PredictionOutcome
from ai.logging_config import get_logger
from ai.pose.landmarks import POSE_CONNECTIONS
from backend.alerts.telegram import AlertResult, TelegramAlertSender, build_sender
from backend.database.repository import EventRepository
from backend.services.preview import PreviewSnapshot

logger = get_logger(__name__)


def describe_camera_source(source: str) -> str:
    """Human-readable label for the configured camera source.

    ``/status`` exposes the raw value (``"0"`` or a path) because it is the setting;
    this label lets the dashboard say *webcam 0* vs *video file: clip.avi* without
    changing the contract or leaking anything about the frames themselves.
    """
    value = str(source).strip()
    if not value:
        return "unconfigured"
    if value.isdigit():
        return f"webcam {value}"
    lowered = value.lower()
    if lowered.startswith(("rtsp://", "http://", "https://")):
        return "network stream"
    return f"video file: {PurePath(value).name}"


class InferenceService:
    """Own the pipeline, the event store and the alert channel for one process."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        pipeline: FallDetectionPipeline | None = None,
        repository: EventRepository | None = None,
        alerter: TelegramAlertSender | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self.repository = repository or EventRepository(self._settings.db_path)
        self.alerter = alerter or build_sender(self._settings)
        self.pipeline = pipeline or FallDetectionPipeline(
            self._settings, on_event=self.handle_event
        )
        self.monitor: "CameraMonitor | None" = None
        self._monitor_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        # One latest frame, only when FALLGUARD_ENABLE_VIDEO_PREVIEW is on. A dedicated
        # lock keeps a 10 Hz preview read from blocking status/alerts calls.
        self._preview_lock = threading.Lock()
        self._preview_snapshot: PreviewSnapshot | None = None
        # The pipeline invokes on_event synchronously while processing a frame. Thread
        # local context binds that callback to the exact confirming frame, even if an
        # API request and camera thread are active at the same time.
        self._frame_context = threading.local()
        self.alerts_sent = 0
        self.alerts_failed = 0

    # ------------------------------------------------------------------ #
    # event handling
    # ------------------------------------------------------------------ #
    def handle_event(self, event: FallEvent) -> dict[str, Any]:
        """Persist a confirmed fall, then alert. Never raises."""
        try:
            self.repository.add(event)
        except Exception:
            logger.error("Failed to persist event %s", event.event_id, exc_info=True)
            return {"persisted": False, "alert": {"sent": False, "error": "persistence failed"}}

        alert: AlertResult
        try:
            photo_jpeg = self._fall_photo()
            alert = self.alerter.send_fall_alert(event, photo_jpeg=photo_jpeg)
        except Exception:
            logger.error("Alert dispatch raised for event %s", event.event_id, exc_info=True)
            alert = AlertResult(sent=False, dry_run=False, message="", error="alert dispatch failed")

        if alert.sent:
            self.alerts_sent += 1
            self.repository.update_status(
                event.event_id, EventStatus.ALERTED, notified=True, note=alert.error
            )
            logger.warning(
                "FALL ALERT SENT: event_id=%s camera=%s confidence=%.3f",
                event.event_id, event.camera_id, event.confidence,
            )
        else:
            self.alerts_failed += 1
            # `alerted` would be a lie, so the event stays `detected` and the reason is recorded.
            self.repository.update_status(
                event.event_id, EventStatus.DETECTED, notified=False, note=alert.error or ""
            )
            logger.warning(
                "FALL ALERT NOT SENT (event still recorded): event_id=%s dry_run=%s error=%s",
                event.event_id, alert.dry_run, alert.error,
            )
        return {"persisted": True, "alert": alert.to_dict()}

    # ------------------------------------------------------------------ #
    # inference passthrough
    # ------------------------------------------------------------------ #
    def process_frame(
        self, frame: np.ndarray, *, timestamp: float | None = None, frame_index: int = 0
    ) -> PredictionOutcome:
        self._frame_context.frame = frame if self._settings.telegram_send_photo else None
        try:
            outcome = self.pipeline.process_frame(
                frame, timestamp=timestamp, frame_index=frame_index
            )
        finally:
            self._frame_context.frame = None
        if self._settings.enable_video_preview:
            self._cache_preview(frame, outcome)
        elif self._preview_snapshot is not None:
            # Privacy mode may be flipped off between runs; drop any earlier pixels.
            self._clear_preview()
        return outcome

    def _fall_photo(self) -> bytes | None:
        """Encode only the confirmed event's camera frame, entirely in memory."""
        frame = getattr(self._frame_context, "frame", None)
        if frame is None or not self._settings.telegram_send_photo:
            return None
        try:
            if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
                raise ValueError("camera frame must be a nonempty BGR image")
            height, width = frame.shape[:2]
            if width > 1280:
                frame = cv2.resize(frame, (1280, max(1, round(height * 1280 / width))))
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            return encoded.tobytes()
        except Exception:
            logger.warning("Could not encode fall photo; sending text alert", exc_info=True)
            return None

    def _cache_preview(self, frame: np.ndarray, outcome: PredictionOutcome) -> None:
        """Keep exactly one latest frame + its pose in RAM. Never raises into the loop.

        A preview is a convenience: if copying or pose lookup fails, fall detection must
        continue untouched. The array is copied because video sources may reuse buffers.
        """
        try:
            snapshot = PreviewSnapshot(
                frame_bgr=frame.copy(),
                landmarks=self.pipeline.current_pose(),
                outcome=outcome.to_dict(),
                frame_index=outcome.frame_index,
            )
        except Exception:
            logger.warning("Could not cache a camera preview frame", exc_info=True)
            return
        with self._preview_lock:
            self._preview_snapshot = snapshot

    def latest_preview(self) -> PreviewSnapshot | None:
        """Return the latest RAM-only preview snapshot, or ``None`` when disabled/empty."""
        if not self.video_preview_enabled:
            return None
        with self._preview_lock:
            return self._preview_snapshot

    @property
    def video_preview_enabled(self) -> bool:
        """Whether the opt-in camera preview is switched on in settings."""
        return bool(self._settings.enable_video_preview)

    def _clear_preview(self) -> None:
        with self._preview_lock:
            self._preview_snapshot = None

    def process_landmarks(
        self, landmarks: np.ndarray | list | None, *, timestamp: float | None = None,
        frame_index: int = 0,
    ) -> PredictionOutcome:
        return self.pipeline.process_landmarks(
            landmarks, timestamp=timestamp, frame_index=frame_index
        )

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    def status(self) -> dict[str, Any]:
        settings = self._settings
        model_info = self.pipeline.model_info()
        return {
            "system": "online",
            "app": {"name": settings.app_name, "version": settings.version,
                    "environment": settings.environment},
            "model": {
                **model_info.to_dict(),
                "architecture": self._metadata_architecture(),
                "checkpoint_present": bool(settings.model_path.is_file()),
            },
            "camera": {
                "id": settings.camera_id,
                "source": settings.camera_source,
                "source_label": describe_camera_source(settings.camera_source),
                "monitor_enabled": settings.enable_monitor,
                "connected": self._camera_connected(),
                "video_preview_enabled": settings.enable_video_preview,
            },
            "config": {
                "sequence_length": settings.sequence_length,
                "confidence_threshold": settings.confidence_threshold,
                "min_fall_frames": settings.min_fall_frames,
                "cooldown_seconds": settings.cooldown_seconds,
                "max_missing_ratio": settings.max_missing_ratio,
                "store_raw_video": settings.store_raw_video,
                "monitor_queue_size": settings.monitor_queue_size,
            },
            "telegram": self.alerter.status(),
            "alerts": {"sent": self.alerts_sent, "failed": self.alerts_failed},
            "events": self.repository.summary(),
            **self._status_with_monitor(),
        }

    def _status_with_monitor(self) -> dict[str, Any]:
        payload = self.pipeline.status()
        monitor = self.monitor
        pipeline = payload.get("pipeline", {})
        pipeline["monitor_queue_size"] = int(self._settings.monitor_queue_size)
        pipeline["monitor_queue_depth"] = monitor.queue_depth if monitor is not None else 0
        pipeline["monitor_dropped_frames"] = monitor.dropped_frames if monitor is not None else 0
        payload["pipeline"] = pipeline
        return payload

    def _camera_connected(self) -> bool:
        if self.monitor is not None and self.monitor.is_running:
            return self.monitor.source_connected
        # Without a monitor thread the camera state is unknown rather than "connected".
        return False

    def _metadata_architecture(self) -> str | None:
        metadata = self.pipeline.predictor.metadata
        value = metadata.get("architecture")
        return str(value) if value else None

    def latest_pose(self) -> dict[str, Any] | None:
        """Latest skeleton for the dashboard. Landmarks only -- never pixels."""
        landmarks = self.pipeline.current_pose()
        if landmarks is None:
            return None
        return {
            "camera_id": self._settings.camera_id,
            "source_label": describe_camera_source(self._settings.camera_source),
            "landmarks": landmarks,
            "connections": [list(pair) for pair in POSE_CONNECTIONS],
            "frame_index": self.pipeline.last_outcome.frame_index
            if self.pipeline.last_outcome
            else 0,
            "privacy_note": (
                "Skeleton landmarks only. FallGuard AI does not retain or serve raw video."
            ),
        }

    # ------------------------------------------------------------------ #
    # optional camera monitor
    # ------------------------------------------------------------------ #
    def start_monitor(self, source_kind: str = "camera", path: str | None = None) -> None:
        """Start the background camera monitor (only when enabled in configuration)."""
        if not self._settings.enable_monitor:
            logger.warning(
                "Monitor start requested but FALLGUARD_ENABLE_MONITOR is false; ignoring"
            )
            return
        with self._lock:
            if self.monitor is not None and self.monitor.is_running:
                logger.warning("Monitor is already running")
                return
            self.monitor = CameraMonitor(
                self, source_kind=source_kind, path=path, settings=self._settings
            )
            self.monitor.start()
        logger.info("Camera monitor started (source=%s)", source_kind)

    def stop_monitor(self) -> None:
        with self._lock:
            monitor = self.monitor
        if monitor is not None:
            monitor.stop()
        self._clear_preview()
        logger.info("Camera monitor stopped")

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        self.stop_monitor()
        self._clear_preview()
        try:
            self.pipeline.close()
        except Exception:  # pragma: no cover - defensive
            logger.warning("Error closing the pipeline", exc_info=True)
        try:
            self.alerter.close()
        except Exception:  # pragma: no cover - defensive
            logger.warning("Error closing the alerter", exc_info=True)
        try:
            self.repository.close()
        except Exception:  # pragma: no cover - defensive
            logger.warning("Error closing the event store", exc_info=True)
        logger.info("Inference service closed")

    def __enter__(self) -> "InferenceService":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class CameraMonitor:
    """Background thread that pumps frames from a source into the pipeline.

    Off by default (``FALLGUARD_ENABLE_MONITOR``). It exists so a deployment can run the
    whole system as one process; the MVP API is happy without it.

    Capture and inference are decoupled by a bounded queue. When inference lags behind
    capture the **oldest queued frame** is discarded, so real-time latency never grows
    without bound. Dropped frames are counted but never written to disk.
    """

    def __init__(
        self,
        service: InferenceService,
        *,
        source_kind: str = "camera",
        path: str | None = None,
        settings: Settings | None = None,
        on_error: Callable[[Exception], None] | None = None,
        queue_size: int | None = None,
    ) -> None:
        from collections import deque

        self._service = service
        self._settings = settings or get_settings()
        self._source_kind = source_kind
        self._path = path
        self._on_error = on_error
        self._queue_size = max(1, int(queue_size or self._settings.monitor_queue_size))
        self._queue: deque = deque()
        self._queue_lock = threading.Lock()
        self._frame_available = threading.Condition(self._queue_lock)
        self._capture_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._source: Any | None = None
        self.frames = 0
        self.errors = 0
        self.dropped_frames = 0

    @property
    def is_running(self) -> bool:
        threads = (self._capture_thread, self._worker_thread)
        return any(thread is not None and thread.is_alive() for thread in threads)

    @property
    def source_connected(self) -> bool:
        return bool(getattr(self._source, "is_connected", False))

    @property
    def queue_depth(self) -> int:
        with self._queue_lock:
            return len(self._queue)

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="fallguard-monitor-capture", daemon=True
        )
        self._worker_thread = threading.Thread(
            target=self._worker_loop, name="fallguard-monitor-worker", daemon=True
        )
        self._capture_thread.start()
        self._worker_thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._frame_available:
            self._frame_available.notify_all()
        for attr in ("_capture_thread", "_worker_thread"):
            thread = getattr(self, attr)
            if thread is not None and thread.is_alive():
                thread.join(timeout=timeout)
            setattr(self, attr, None)
        with self._queue_lock:
            self._queue.clear()
        if self._source is not None:
            try:
                self._source.close()
            except Exception:  # pragma: no cover - defensive
                logger.warning("Error closing the monitor source", exc_info=True)
            self._source = None

    def _enqueue(self, source_frame: Any) -> None:
        with self._frame_available:
            if len(self._queue) >= self._queue_size:
                # Drop the oldest queued frame; the newest capture stays representative of
                # "now", which matters more than replaying stale motion for fall detection.
                self._queue.popleft()
                self.dropped_frames += 1
                logger.debug(
                    "Monitor queue full (%d): dropped oldest queued frame (total dropped=%d)",
                    self._queue_size, self.dropped_frames,
                )
            self._queue.append(source_frame)
            self._frame_available.notify()

    def _dequeue(self) -> Any | None:
        with self._frame_available:
            while not self._queue and not self._stop.is_set():
                self._frame_available.wait(timeout=0.25)
            if not self._queue:
                return None
            return self._queue.popleft()

    def _capture_loop(self) -> None:  # pragma: no cover - exercised via integration paths
        from ai.sources.video_source import build_source

        try:
            self._source = build_source(
                self._source_kind, settings=self._settings, path=self._path
            )
        except Exception as exc:
            self.errors += 1
            logger.error("Monitor could not open source %r: %s", self._source_kind, exc)
            self._stop.set()
            with self._frame_available:
                self._frame_available.notify_all()
            if self._on_error:
                self._on_error(exc)
            return

        logger.info(
            "Monitor capture started (source=%s, queue_size=%d)",
            self._source_kind, self._queue_size,
        )
        # Replay a recorded clip at its own frame rate. A webcam already blocks for each
        # frame, so the measured delay is ~0 there; a video file would otherwise be read
        # in milliseconds, the bounded queue would drop all but the last two frames and
        # the pipeline would see a 2-frame "clip". Pacing keeps the captured timeline
        # faithful without writing anything to disk.
        last_timestamp: float | None = None
        last_wall: float | None = None
        try:
            while not self._stop.is_set():
                try:
                    source_frame = self._source.read()
                except Exception as exc:
                    self.errors += 1
                    logger.error("Monitor source raised on read: %s", exc, exc_info=True)
                    if self._on_error:
                        self._on_error(exc)
                    self._stop.set()
                    with self._frame_available:
                        self._frame_available.notify_all()
                    break
                if source_frame is None:
                    if self._source_kind == "camera":
                        self._stop.wait(self._settings.target_fps / 4.0)
                        continue
                    logger.info("Monitor source %r reached end of stream", self._source_kind)
                    self._stop.set()
                    with self._frame_available:
                        self._frame_available.notify_all()
                    break

                now = time.monotonic()
                if last_timestamp is not None and last_wall is not None:
                    expected = float(source_frame.timestamp) - last_timestamp
                    delay = expected - (now - last_wall)
                    # Cap the wait so a clock discontinuity cannot stall shutdown.
                    if delay > 0.0 and self._stop.wait(min(delay, 1.0)):
                        break
                    now = time.monotonic()
                last_timestamp = float(source_frame.timestamp)
                last_wall = now
                self._enqueue(source_frame)
        finally:
            logger.info("Monitor capture finished (dropped=%d)", self.dropped_frames)

    def _worker_loop(self) -> None:  # pragma: no cover - exercised via integration paths
        logger.info("Monitor worker started")
        try:
            while True:
                source_frame = self._dequeue()
                if source_frame is None:
                    if self._stop.is_set() and self.queue_depth == 0:
                        break
                    continue
                try:
                    self._service.process_frame(
                        source_frame.frame,
                        timestamp=source_frame.timestamp,
                        frame_index=source_frame.index,
                    )
                    self.frames += 1
                except Exception as exc:
                    self.errors += 1
                    logger.error("Monitor failed to process a frame: %s", exc, exc_info=True)
        finally:
            logger.info(
                "Monitor worker finished after %d frames (%d errors, %d dropped)",
                self.frames, self.errors, self.dropped_frames,
            )
