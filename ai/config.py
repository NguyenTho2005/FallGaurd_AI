"""Central configuration for FallGuard AI.

Every tunable in the system is defined exactly once, here, and is overridable through
environment variables (optionally loaded from a ``.env`` file) using the ``FALLGUARD_``
prefix.  No other module is allowed to read an environment variable for a tunable
value: this is what keeps training-time and inference-time behaviour identical.

Example
-------
    FALLGUARD_SEQUENCE_LENGTH=45 FALLGUARD_CONFIDENCE_THRESHOLD=0.75 uvicorn backend.main:app
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

ENV_PREFIX = "FALLGUARD_"


class Settings(BaseSettings):
    """Application settings, populated from the environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=os.environ.get("FALLGUARD_ENV_FILE", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -- general ---------------------------------------------------------- #
    app_name: str = "FallGuard AI"
    version: str = "0.1.0"
    environment: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    log_file: str | None = None
    log_json: bool = False

    # -- filesystem ------------------------------------------------------- #
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    db_path: Path = PROJECT_ROOT / "data" / "fallguard.db"
    samples_dir: Path = PROJECT_ROOT / "data" / "samples"

    # -- pose estimation -------------------------------------------------- #
    pose_model_path: Path = PACKAGE_ROOT / "pose" / "mediapipe_models" / "pose_landmarker_lite.task"
    pose_num_poses: int = Field(default=1, ge=1, le=10)
    pose_min_detection_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    pose_min_presence_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    pose_min_tracking_confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    # -- low-light enhancement (on by default; measured on real clips) ---- #
    #: Apply LAB-CLAHE + adaptive gamma before pose estimation. Enabled by default
    #: because the A/B on CAUCAFall's 0-lux subjects recovered +13.1 pp pose detection
    #: on dark fall clips with no change on the well-lit control (see
    #: reports/lowlight_ab_t85.md and IMPLEMENTATION_STATUS.md).
    low_light_enhancement: bool = True
    #: Mean luminance (0-255) below which a frame is considered dark. 85, not 60: the
    #: CAUCAFall "0 lux" clips measure ~69.6/255 because of camera auto-gain, so a 60
    #: threshold never fires. 85 engages on those clips and stays neutral at 127-130 lux.
    low_light_threshold: float = Field(default=85.0, ge=0.0, le=255.0)
    #: CLAHE clip limit for the LAB L channel.
    low_light_clip_limit: float = Field(default=2.0, ge=0.0, le=10.0)
    #: Upper bound of the adaptive gamma exponent (>1 brightens shadows).
    low_light_gamma_max: float = Field(default=1.6, ge=1.0, le=4.0)

    # -- preprocessing ---------------------------------------------------- #
    #: Landmarks below this visibility are treated as missing.
    min_landmark_visibility: float = Field(default=0.5, ge=0.0, le=1.0)
    #: Rotate the body so the torso axis is vertical (cancels camera tilt).
    rotation_normalization: bool = True
    #: Zero-based indices of the body landmarks that must be valid to accept a frame.
    required_landmark_indices: tuple[int, ...] = (11, 12, 23, 24)

    # -- temporal sequence ------------------------------------------------ #
    sequence_length: int = Field(default=30, ge=2, le=600)
    #: Highest tolerated share of pose-less frames inside a ready window.
    max_missing_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    #: Target processing rate for live sources; used to synthesise frame timestamps.
    target_fps: float = Field(default=30.0, gt=0.0)

    # -- model ------------------------------------------------------------ #
    model_backend: Literal["keras", "mock"] = "keras"
    model_path: Path = PROJECT_ROOT / "models" / "fallguard_lstm.keras"
    model_metadata_path: Path = PROJECT_ROOT / "models" / "fallguard_lstm.meta.json"
    lstm_units: int = Field(default=64, ge=8, le=512)
    bilstm_units: int = Field(default=64, ge=8, le=512)
    dropout_rate: float = Field(default=0.3, ge=0.0, lt=1.0)

    # -- fall event confirmation ------------------------------------------ #
    confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    min_fall_frames: int = Field(default=8, ge=1, le=300)
    cooldown_seconds: float = Field(default=30.0, ge=0.0)

    # -- camera / source -------------------------------------------------- #
    camera_id: str = "camera_01"
    camera_source: str = "0"  # webcam index, RTSP URL, or a video file path
    frame_width: int = Field(default=640, ge=64, le=4096)
    frame_height: int = Field(default=480, ge=64, le=4096)

    # -- api -------------------------------------------------------------- #
    api_host: str = "0.0.0.0"  # noqa: S104 - container/host binding is intentional
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_title: str = "FallGuard AI API"
    #: When non-empty, every endpoint except ``/health`` (and the docs) requires the
    #: ``X-API-Key`` header to match this value. Empty = auth disabled (local dev/tests).
    api_key: str = ""
    #: CORS allow-list. ``["*"]`` keeps the local Streamlit dashboard working; set an
    #: explicit list in production. A comma-separated env value is also accepted.
    #: ``NoDecode`` keeps pydantic-settings from requiring JSON for env values; the
    #: validator below accepts either JSON or ``a,b``.
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["*"])
    #: Run the camera monitor thread inside the API process.
    enable_monitor: bool = False
    #: Opt-in live camera preview rendered **in RAM only** for local calibration/demo.
    #: Disabled by default so the API never holds frame pixels unless asked. When on,
    #: only the single latest frame is kept in memory; nothing is ever written to disk.
    enable_video_preview: bool = False
    #: Bounded capture→inference queue used by the monitor thread. When inference lags,
    #: the oldest queued frame is dropped so real-time latency never grows without bound.
    #: A depth of 2 keeps one frame being inferred and at most one fresh frame waiting.
    monitor_queue_size: int = Field(default=2, ge=1, le=64)
    #: Never write frames or videos to disk. Enforced by the code paths, kept as
    #: an explicit, auditable flag.
    store_raw_video: bool = False

    # -- alerts ----------------------------------------------------------- #
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    telegram_enabled: bool = True
    telegram_api_base: str = "https://api.telegram.org"
    telegram_timeout_seconds: float = Field(default=10.0, gt=0.0)
    telegram_max_retries: int = Field(default=3, ge=0, le=10)
    #: Attach the confirming camera frame to live Telegram fall alerts. The JPEG is
    #: encoded in memory and is never written to the event store or local disk.
    telegram_send_photo: bool = True
    #: With no token configured, alerts are rendered and logged but not sent.
    telegram_dry_run: bool = True

    # -- training --------------------------------------------------------- #
    batch_size: int = Field(default=32, ge=1, le=1024)
    epochs: int = Field(default=20, ge=1, le=1000)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    validation_split: float = Field(default=0.2, gt=0.0, lt=1.0)
    test_split: float = Field(default=0.2, gt=0.0, lt=1.0)
    early_stopping_patience: int = Field(default=5, ge=1, le=100)
    random_seed: int = Field(default=20240917, ge=0)

    # -- skeleton augmentation (training split only, opt-in) -------------- #
    #: Off by default for backward compatibility. When on, augmentation is applied to the
    #: training groups **after** the group-disjoint split; validation/test are untouched.
    augment_training: bool = False
    #: Per-operation probability of applying mirror / jitter / dropout / speed scaling.
    augment_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    #: Standard deviation of the Gaussian coordinate jitter (normalised units).
    augment_jitter_std: float = Field(default=0.01, ge=0.0, le=0.1)
    #: Probability of a simulated pose-dropout event per sample.
    augment_dropout_probability: float = Field(default=0.3, ge=0.0, le=1.0)
    #: Longest contiguous dropout burst (frames).
    augment_dropout_max_frames: int = Field(default=5, ge=1, le=60)
    #: Largest number of landmarks zeroed in a partial-occlusion event.
    augment_dropout_max_landmarks: int = Field(default=8, ge=1, le=33)
    #: Temporal speed-scaling range (0.85x .. 1.15x bridges 23 FPS vs 30 FPS sources).
    augment_speed_min: float = Field(default=0.85, gt=0.1, le=1.0)
    augment_speed_max: float = Field(default=1.15, ge=1.0, le=3.0)
    #: Number of augmented copies produced per training sample (original is kept).
    augment_copies: int = Field(default=1, ge=1, le=5)

    # -- validation ------------------------------------------------------- #
    @field_validator("db_path", "model_path", "model_metadata_path", "pose_model_path",
                     "data_dir", "models_dir", "reports_dir", "samples_dir", mode="after")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        """Expand ``~`` and anchor relative paths to the project root.

        ``.env.example`` ships repo-relative paths (``models/…``), and ``.env`` is loaded
        before the working directory is known, so a relative path must not silently mean
        "whatever cwd the process happens to have". Anchoring keeps `uvicorn` from
        ``/`` behaving like `uvicorn` from the repo root.
        """
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}:
            raise ValueError(f"invalid log level: {value!r}")
        return level

    @field_validator("telegram_bot_token", "telegram_chat_id", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> object:
        """Accept a JSON list or a comma-separated env string."""
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return ["*"]
            if text.startswith("["):
                import json

                try:
                    parsed = json.loads(text)
                except ValueError:
                    parsed = None
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            return [part.strip() for part in text.split(",") if part.strip()]
        return value

    @model_validator(mode="after")
    def _check_speed_range(self) -> "Settings":
        if self.augment_speed_min > self.augment_speed_max:
            raise ValueError(
                "augment_speed_min must be <= augment_speed_max "
                f"(got {self.augment_speed_min} > {self.augment_speed_max})"
            )
        return self

    @model_validator(mode="after")
    def _check_split_fractions(self) -> "Settings":
        if self.test_split + self.validation_split >= 1.0:
            raise ValueError(
                "test_split + validation_split must be < 1.0, otherwise no windows would "
                f"be left for training (got {self.test_split} + {self.validation_split})"
            )
        return self

    # -- derived helpers -------------------------------------------------- #
    @property
    def telegram_configured(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def alerts_dir(self) -> Path:
        return self.reports_dir / "alerts"

    def ensure_directories(self) -> None:
        """Create the runtime directories the application writes into."""
        for path in (
            self.data_dir,
            self.models_dir,
            self.reports_dir,
            self.samples_dir,
            self.raw_dir,
            self.processed_dir,
            self.alerts_dir,
            self.db_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    settings = Settings()
    settings.ensure_directories()
    return settings


def reload_settings() -> Settings:
    """Clear the cache and rebuild settings (used by tests and the demo script)."""
    get_settings.cache_clear()
    return get_settings()
