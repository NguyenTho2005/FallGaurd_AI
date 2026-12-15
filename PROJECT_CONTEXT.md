# PROJECT_CONTEXT.md — FallGuard AI

> **Tệp cũ:** Bản tổng quan hiện hành theo tên được yêu cầu là
> [PROJECT-CONTEXT.md](PROJECT-CONTEXT.md). Nội dung chi tiết bên dưới là ảnh chụp
> ngày 2026-12-10 và có thể đã lệch với code hiện tại, nhất là camera preview,
> quy trình demo và số lượng test. Hãy bắt đầu từ tệp mới và kiểm chứng bằng code.

> **Archived snapshot:** a self-contained, high-density onboarding brief for a third-party
> LLM (Gemini, Claude, ChatGPT, local models) that has **no access to this repository's
> history or conversation**. It captures the stack, the architecture, the data contracts,
> the directory map, the design rules, the measured numbers and the open problems.
>
> **Verified:** 2026-12-10 against the working tree (`git status`, `pytest --collect-only`,
> `ai/config.py`, `backend/api/*`, `backend/database/repository.py`, `models/*.meta.json`,
> `reports/*`, `data/processed/*/ingestion_summary.json`, `run.sh`).
>
> **Rule for the reader:** treat code and generated reports as the source of truth.
> This snapshot no longer takes precedence over newer documentation. Start with
> `PROJECT-CONTEXT.md` and verify any detailed claim against its source.
>
> Tài liệu này viết bằng tiếng Anh để khớp với code, docstring và tên biến trong repo.

---

## 0. Read-me-first: repository state

| Fact | Value |
|---|---|
| Project root | `/media/tho/NEW DATA1/FallGuard_AI` |
| Git remote/HEAD | `origin/main` → `https://github.com/NguyenTho2005/FallGaurd_AI.git`; Phases 1–3 are committed (run `git log --oneline` for the current hash) |
| Working tree | **Clean** after the Phase 1–3 commit; generated data, models, reports, `.env` and `.venv/` are git-ignored |
| Consequence | `git log` now reflects the low-light, CV, UR Fall, audit-log, augmentation and docs work. Metrics still live in `reports/*.json`, which is ignored — regenerate them, do not expect them in a clone. |
| Python | 3.12.3 in `.venv/` — `python` is **not** on `PATH`; use `.venv/bin/python` or `./run.sh` |
| Install dirs | `ai/` (6.0k LOC) · `backend/` (1.9k) · `frontend/` (0.5k) · `scripts/` (7.3k) · `tests/` (7.2k) ≈ 22.8k LOC, 98 `.py` files |
| Test collection | **567 tests = 556 fast + 11 `slow`** (473 unit + 94 integration) |
| Data/models/reports | **git-ignored** — present locally only; a clone has none of them |

**Installed versions (verified, not just declared):** numpy 2.5.3 · TensorFlow 2.21.0
(CPU) · mediapipe 1.0.1 · OpenCV 5.0.0 · FastAPI 0.142.2 · pydantic 2.13.5 ·
Streamlit 1.64.0.

---

## 1. Quick facts card

| Question | Answer |
|---|---|
| What is it? | A **prototype** fall-event detector from a single RGB camera. Pose only, no video storage. |
| Input | Webcam index, RTSP/HTTP stream, video file, or 33 landmarks posted to the API |
| Model | Keras **LSTM** (default) or BiLSTM over a 30-frame × 145-feature window |
| Output | A `FallEvent` in SQLite + Telegram alert + Streamlit dashboard skeleton |
| Dataset | CAUCAFall v5 (real, CC BY 4.0, 10 subjects); UR Fall as zero-shot external test |
| In-domain quality | 5-fold Leave-2-Subjects-Out **F1 0.8832 ± 0.0967** raw / **0.8990 ± 0.0812** enhanced (baseline LSTM) |
| Cross-domain quality | UR Fall zero-shot **F1 0.269–0.302** — the biggest known weakness |
| Throughput | ≈ **6.8 FPS** end-to-end on CPU (pose 50 ms, Keras batch-1 inference 96 ms) |
| Privacy | Raw frames never written; only landmarks in memory + event metadata in SQLite |
| Status | MVP complete and measured; **not** a medical device, **not** production-certified |
| Primary audience | A caregiver/operator who verifies every alert manually |

**⚠ Canonical disclaimer (must survive any summary):** *Not a medical device. Does not
diagnose. Flags **possible** falls for human verification. Must not replace emergency
services or human supervision.*

---

## 2. What the system does — end-to-end

```
Camera / RTSP / video file
  → OpenCV BGR frame
  → (optional) low-light enhancement: LAB-CLAHE + adaptive gamma on dark frames
  → MediaPipe PoseLandmarker (Tasks API, VIDEO mode) → 33 × [x, y, z, visibility]
  → PoseNormalizer  (hip-centred, torso-rotated, torso-scaled)
  → PosePreprocessor → 145-D feature vector (xyz 99 + vis 33 + kine 12 + present 1)
  → SequenceBuffer   → (30, 145) sliding window, pose gaps preserved as zeros
  → FallPredictor    → p(fall) ∈ [0, 1]   (Keras LSTM | deterministic mock)
  → FallDetector     → threshold → N consecutive windows → cooldown
  → FallEvent        → SQLite persist FIRST → Telegram alert SECOND
  → FastAPI JSON     → Streamlit dashboard (skeleton + metadata, never footage)
```

**The core safety rule:** *a prediction is not an alert.* A fall event requires
`p ≥ 0.80` on `MIN_FALL_FRAMES = 8` **consecutive** windows, followed by a
`COOLDOWN_SECONDS = 30` lockout. Single spikes and pose dropouts cannot raise an alert.

---

## 3. Tech stack

### 3.1 Runtime dependencies (`requirements.txt`, Python ≥ 3.11)

| Dependency | Constraint | Role | Notes |
|---|---|---|---|
| numpy | `>=1.26,<3` | feature tensors | installed 2.5.3 |
| opencv-contrib-python-headless | `>=4.9,<6` | frame capture/IO | headless → no X11 dependency on servers |
| mediapipe | `>=1.0,<2` | pose estimation | **1.x exposes only the Tasks API**; `mp.solutions.pose` no longer exists |
| tensorflow-cpu | `>=2.16,<3` | Keras 3 model | CPU-only; no GPU needed for tests/training |
| fastapi | `>=0.110,<1` | HTTP API | |
| uvicorn[standard] | `>=0.27,<1` | ASGI server | see the `--workers` warning in §11 |
| pydantic / pydantic-settings | `>=2.6,<3` / `>=2.2,<3` | schemas + env config | |
| streamlit | `>=1.32,<2` | dashboard | `st.fragment(run_every=…)` needs ≥ 1.37 |
| requests | `>=2.31,<3` | dashboard → API | **pinned explicitly**; only transitive via Streamlit before |
| httpx | `>=0.27,<1` | Telegram transport | prefer for new backend HTTP code |
| python-dotenv | `>=1.0,<2` | `.env` loading | |
| scikit-learn / pandas / matplotlib | `>=1.4,<2` / `>=2.2,<4` / `>=3.8,<4` | metrics/reports/skeleton | |
| pytest / pytest-asyncio | `>=8.0,<10` / `>=0.23,<2` | tests | `pytest.ini` markers: `slow`, `model`, `integration` |

### 3.2 External services / assets

| Item | Detail |
|---|---|
| MediaPipe asset | `scripts/download_mediapipe_model.py` → `pose_landmarker_lite.task` (~5.5 MB, git-ignored) from `storage.googleapis.com/mediapipe-models`. Variants: lite/full/heavy. Missing asset degrades, does not crash: `/predict` still accepts landmarks; `/status` reports estimator unavailable. |
| Telegram Bot API | `https://api.telegram.org/bot<TOKEN>/sendMessage`. Token/chat id from env only. **Dry-run by default.** Backoff `min(2^(n-1), 8)` s; 429/5xx retried, other 4xx not. |
| FastAPI | port `8000` (`FALLGUARD_API_PORT`), host `0.0.0.0`, Swagger at `/docs`, ReDoc at `/redoc`. |
| Streamlit | port `8501` via `run.sh dashboard/both`; talks to `FALLGUARD_API_URL` (sidebar override). |
| SQLite | `data/fallguard.db`, WAL mode, schema **v2**, tables `fall_events` + `event_audit_log`, row cap 5,000 (oldest pruned). |

### 3.3 Where things run

| Process | Command |
|---|---|
| API | `.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000` |
| Dashboard | `.venv/bin/streamlit run frontend/streamlit_app.py --server.port 8501` |
| Both | `./run.sh both` |
| Offline demo | `./run.sh demo` (needs no camera/dataset/checkpoint; prints `DEMO MODE`) |

---

## 4. Repository structure (annotated, caches omitted)

```
FallGuard_AI/
├── ai/                          # model-side core. KNOWS NOTHING about HTTP/Telegram/SQLite.
│   ├── config.py                # SINGLE source of truth for every tunable (FALLGUARD_* env)
│   ├── logging_config.py        # structured logging + SecretRedactionFilter (tokens/chat ids)
│   ├── pose/
│   │   ├── landmarks.py         # 33 MediaPipe indices, connections, PoseFrame/PoseSample
│   │   ├── pose_estimator.py    # Tasks-API PoseLandmarker wrapper (VIDEO mode, monotonic ts)
│   │   ├── low_light.py         # LAB-CLAHE + adaptive gamma (ON by default, threshold 85)
│   │   └── synthetic.py         # offline stick-figure renderer + watermark for demo data
│   ├── preprocessing/
│   │   ├── pose_normalizer.py   # hip-centre, torso-rotation, torso-scale → NormalizedPose
│   │   └── pose_preprocessor.py # 145-D vector, FEATURE_SPEC_VERSION = "1.0.0"
│   ├── models/
│   │   ├── lstm.py              # build_lstm / build_bilstm / build_model (Keras 3)
│   │   ├── predictor.py         # load + serving-contract validation + predict (ModelInfo)
│   │   └── mock_model.py        # deterministic kinematic heuristic, 0 parameters
│   ├── inference/
│   │   ├── sequence_buffer.py   # ring buffer (30,145), gap preservation, density gate
│   │   ├── fall_detector.py     # FallEvent state machine: threshold→consecutive→cooldown
│   │   └── pipeline.py          # FallDetectionPipeline wiring, thread-safe (RLock)
│   ├── training/
│   │   ├── dataset.py           # .npy/video loaders, windowing, group_split, leakage guard
│   │   ├── augmentation.py      # mirror+jitter+dropout+speed, TRAIN groups only, opt-in
│   │   ├── cv.py                # deterministic Leave-2-Subjects-Out folds + masks
│   │   └── trainer.py           # split→fit→checkpoint + .meta.json (serving contract)
│   ├── evaluation/evaluate.py   # metrics, refusal-on-empty, SYNTHETIC labelling, reports
│   └── sources/video_source.py  # FrameSource protocol: Camera / VideoFile / Synthetic
├── backend/                     # FastAPI. Depends on ai, never the reverse.
│   ├── main.py                  # create_app(), lifespan, CORS, API-key middleware, 500 handler
│   ├── api/routes.py            # /health /status /predict /events /events/{id} /audit /pose
│   ├── api/schemas.py           # pydantic request/response contracts
│   ├── services/inference_service.py # pipeline + repository + alerter + CameraMonitor
│   ├── database/repository.py   # EventRepository (stdlib sqlite3, thread-safe, pruned, WAL)
│   └── alerts/                  # telegram.py (transport+retry) + formatter.py (message)
├── frontend/
│   ├── streamlit_app.py         # dashboard: status / live skeleton / history / ack / privacy
│   ├── live_pose.py             # browser canvas skeleton (~10 Hz, auto-fit, no pixels)
│   └── skeleton.py              # matplotlib 33-joint renderer (headless/reports/tests)
├── scripts/                     # CLI entry points (see §13)
│   ├── demo.py                              # offline full-pipeline demo, DEMO MODE banner
│   ├── generate_sample_data.py              # 18 synthetic recordings + per-frame labels
│   ├── extract_landmarks.py                 # video/manifest → .npy (no frames written)
│   ├── train.py                             # --synthetic | --data, --architecture lstm|bilstm
│   ├── evaluate.py                          # metrics → reports/, refuses to fabricate
│   ├── tune_threshold.py                    # validation-split-only threshold sweep
│   ├── compare_models.py                    # LSTM vs BiLSTM on the same split
│   ├── benchmark.py                         # FPS + per-stage latency
│   ├── test_telegram.py                     # [TEST] alert, dry-run default
│   ├── download_caucafall.py                # Mendeley API → Subject N/<Activity>/ tree
│   ├── prepare_caucafall.py                 # CAUCAFall → .npy + timeline + manifest
│   ├── evaluate_caucafall.py                # per-subject held-out report
│   ├── cv_caucafall.py                      # 5-fold Leave-2-Subjects-Out CV
│   ├── ab_low_light.py                      # OFF vs ON pose-detection A/B
│   ├── check_lowlight_parity.py             # train/serve parity on held-out subjects
│   ├── download_urfall.py                   # resumable UR Fall RGB + CSV download
│   ├── prepare_urfall.py                    # UR Fall → .npy, external_test role
│   ├── evaluate_cross_dataset.py            # zero-shot CAUCAFall checkpoints on UR Fall
│   ├── promote_model.py                     # train + validation-selected threshold → sidecar
│   └── download_mediapipe_model.py
├── data/                        # git-ignored except placeholders
│   ├── raw/caucafall/           # 100 .avi + 20,099 .txt + manifest (152 MB)
│   ├── raw/ur_fall/             # 70 camera-0 .mp4 + 2 CSVs (94 MB)
│   ├── raw/benchmarks/          # caucafall_400f.avi (28 MB)
│   ├── processed/caucafall/     # 202 files = 100 .npy + 100 .json + manifest + summary
│   ├── processed/caucafall_enhanced/ # same 202 files, low-light enhancement applied
│   ├── processed/ur_fall/       # 142 files = 70 .npy + 70 .json + manifest + summary
│   ├── processed/synthetic/     # 36 files (18 recordings × .npy/.json)
│   ├── samples/clips/           # 18 synthetic scenario clips + 1 room reference (46 MB)
│   └── fallguard.db             # SQLite, schema v2
├── models/                      # git-ignored checkpoints + README.md
│   ├── fallguard_lstm.keras     # synthetic default, 56,453 params, runs a fresh clone
│   ├── caucafall_lstm.keras     # real baseline, 56,453 params
│   ├── caucafall_bilstm.keras   # real BiLSTM, 112,261 params
│   ├── caucafall_lstm_v2.keras  # PROMOTED, 56,453 params, threshold 0.90
│   └── cv_caucafall/            # 15 checkpoints + 15 sidecars (3 variants × 5 folds, raw)
│   └── cv_caucafall_enhanced/   # the same 15 on the enhanced corpus (separate, additive)
├── reports/                     # git-ignored measured artefacts (see §10)
├── tests/
│   ├── unit/                    # 471 fast unit tests
│   └── integration/             # 94 integration/API/dashboard/training tests
├── docs/                        # architecture, model, api, testing, deployment, privacy,
│                                # DATASET_PIPELINE, prd-source-vi
├── PRD.md                       # engineering PRD (English, authoritative)
├── IMPLEMENTATION_PLAN.md       # plan, architecture decisions, assumptions A1–A14
├── IMPLEMENTATION_STATUS.md     # what is done/partial/blocked + measured metrics
├── handover-brief-context.md    # Phase 1/2 handover: changes, files, evidence, commands
├── Use.md                       # Vietnamese quick-start
├── PROJECT_CONTEXT.md           # this file
└── requirements.txt · pytest.ini · run.sh · .env.example · .gitignore
```

---

## 5. Architecture & component responsibilities

### 5.1 Layering rule

```
backend  →  ai          (one-way only)
frontend →  backend HTTP
scripts  →  ai + backend
```

`ai/` **never** imports `backend/`, never touches HTTP, Telegram or SQLite. This is why
`scripts/demo.py`, the API and the tests execute the *same* inference code.

### 5.2 Responsibilities

| Layer | Owns | Must not |
|---|---|---|
| `ai/pose` | frames → landmarks; low-light preprocessing | know about events or alerts |
| `ai/preprocessing` | landmarks → 145-D vector | read env directly |
| `ai/inference` | buffer, model call, event state machine | persist or notify |
| `backend/services` | pipeline + repository + alerter wiring; optional camera thread | re-implement inference |
| `backend/database` | SQLite persistence, status updates, audit log, pruning | compute predictions |
| `backend/alerts` | message formatting, HTTP retry/backoff, dry-run | lose an event if Telegram fails |
| `frontend` | polling, skeleton rendering, ack button | receive raw video |

### 5.3 Concurrency & lifecycle

- `FallDetectionPipeline` holds **one `RLock`**; API thread and optional monitor thread push
  concurrently.
- `InferenceService` is created in FastAPI `lifespan` and released deterministically.
- `CameraMonitor` (off by default) decouples capture from inference with a **bounded queue**
  (`FALLGUARD_MONITOR_QUEUE_SIZE`, default 2). On lag it drops the **oldest** frame so
  latency cannot grow without bound; counters appear in `/status.pipeline`.
- Clocks are injectable in `FallDetector` and `SequenceBuffer`; tests never sleep.

### 5.4 Failure philosophy

Per-frame or per-stage failure **never crashes the pipeline**. It degrades to a neutral
value (`p=0.0`, `pose=None`, `present=0`), logs loudly and increments a counter. External
resources are closed via context managers.

---

## 6. Data contracts

### 6.1 Pose objects (`ai/pose/landmarks.py`)

| Type | Fields | Notes |
|---|---|---|
| `PoseFrame` (frozen) | `landmarks (33,4) float32 [x,y,z,vis]`, `timestamp:float`, `frame_index:int`, `width/height:int` | views `.xy (33,2)`, `.visibility (33,)`, `.mean_visibility()` |
| `PoseSample` | `frames:list[PoseFrame]`, `label:int`, `group_id:str`, `source:str`, `frame_labels: np.ndarray\|None` | training unit; `to_array() → (T,33,4)` |

`group_id` = recording/subject identity. Splitting is **group-disjoint**, never window-random.

### 6.2 Normalised pose (`pose_normalizer.py`)

`NormalizedPose`: `coordinates (33,3)` rotated (LSTM input), `unaligned (33,3)` for
kinematics, `valid (33,)` mask, `scale:float` (torso length), `center:tuple`.

### 6.3 The 145-D feature vector (`pose_preprocessor.py`, version `"1.0.0"`)

| Block | Size | Content |
|---|---:|---|
| `xyz` | 99 | 33 landmarks × (x, y, z), normalised |
| `vis` | 33 | per-landmark visibility (0 when missing) |
| `kine` | 12 | `torso_lean_deg`, `hip_height_above_ankles`, `shoulder_height_above_hip`, `bbox_aspect_ratio`, `bbox_center_y`, `bbox_height`, `elbow_angle_left`, `elbow_angle_right`, `knee_angle_left`, `knee_angle_right`, `wrist_separation`, `ankle_separation` |
| `present` | 1 | `1.0` when the frame is usable; **index 144** |

Changing this layout **invalidates every checkpoint** — bump `FEATURE_SPEC_VERSION`
deliberately if you ever do it.

### 6.4 Windowed dataset

`WindowedDataset`: `x:(N,30,145) f32`, `y:(N,){0,1}`, `groups:(N,)object`,
`sequence_length`, `feature_dim`, `label_names {0:"non_fall", 1:"fall"}`.

### 6.5 Events

**`FallEvent`** (frozen; constructed only by `FallDetector`):
`event_id` (uuid4 hex), `timestamp` (ISO-8601 UTC), `camera_id`, `prediction="FALL"`,
`confidence`, `status: EventStatus`, `peak_confidence`, `window_frames`, `source`,
`notified:bool`, `note:str`.

`EventStatus` = `DETECTED | ALERTED | ACKNOWLEDGED | FALSE_POSITIVE`.

**`PredictionOutcome`** (per frame): `frame_index`, `timestamp`, `pose_detected`,
`sequence_ready`, `fall_probability`, `prediction("FALL"|"NORMAL")`, `above_threshold`,
`event:FallEvent|None`, `confidence`, `camera_id`; `.to_dict()` backs `/predict`.

### 6.6 SQLite schema v2 (`backend/database/repository.py`)

```sql
fall_events(
  event_id TEXT PRIMARY KEY, timestamp TEXT, camera_id TEXT, prediction TEXT,
  confidence REAL, peak_confidence REAL, status TEXT, window_frames INTEGER,
  source TEXT, notified INTEGER, note TEXT, created_at TEXT,
  updated_at TEXT NOT NULL DEFAULT ''
)
indexes: timestamp DESC, camera_id, status

event_audit_log(
  audit_id INTEGER PK AUTOINCREMENT, event_id TEXT, old_status TEXT,
  new_status TEXT, note TEXT, changed_at TEXT
)
index: (event_id, changed_at)
```

- WAL mode; one connection per operation via context manager; thread-safe.
- `max_events = 5000`, oldest pruned after insert.
- v1 → v2 migrates **in place** by adding `updated_at`.
- Persist-then-alert: a Telegram failure leaves status `detected` with the reason in
  `note`; it never falsely records `alerted`.

---

## 7. REST API

All JSON. Interactive docs at `/docs`. Errors: `404` unknown event, `409` buffer not
ready, `422` validation, `500` generic handler.

| Method | Path | Purpose / contract |
|---|---|---|
| GET | `/health` | Liveness only, **no I/O**, never slow. `{status: ok\|degraded, service, version, environment, timestamp}` |
| GET | `/status` | Model, camera, config, pipeline counters, detector, Telegram, events, privacy posture |
| POST | `/predict` | With `landmarks (33,4)`: advances state. With `{}`: re-scores the live buffer read-only; `409` if not ready |
| GET | `/events` | Newest first. `limit ≤ 1000`, `offset`, `camera_id`, `status`; `total` respects filters |
| GET | `/events/{id}` | One event, `404` if unknown |
| GET | `/events/{id}/audit` | Status-transition history, oldest first, `limit ≤ 1000` |
| PATCH | `/events/{id}` | `{status: detected\|alerted\|acknowledged\|false_positive, note≤500}`; writes an audit row |
| GET | `/pose/latest` | Latest 33 landmarks + connections, **no pixels**; `404` before first frame |

**Auth (opt-in):** if `FALLGUARD_API_KEY` is non-empty, every route except `/health`, `/`,
`/docs*`, `/redoc*` and `OPTIONS` requires `X-API-Key` (constant-time compare). Empty key =
auth disabled. Failures are logged and the key is redacted.

**CORS:** `FALLGUARD_CORS_ORIGINS`, default `["*"]` (JSON list or comma-separated).
Narrow it in production. Methods: GET/POST/PATCH/OPTIONS.

**Schemas** (`backend/api/schemas.py`): `HealthResponse`, `ModelStatus`, `CameraStatus`,
`TelegramStatus`, `PipelineStatus` (incl. `monitor_queue_size/depth/dropped_frames`),
`StatusResponse`, `PredictRequest` (`extra="forbid"`), `PredictResponse`, `EventResponse`
(+ `updated_at`), `EventAuditEntry/Response`, `EventListResponse`, `EventStatusUpdate`,
`PoseResponse`, `ErrorResponse`.

**Model fallback:** `create_predictor(allow_missing=True)` — a missing or contract-mismatched
checkpoint degrades loudly to `MockFallModel` (kinematic heuristic, 0 params, Keras-compatible
`(N,1)` output). Visible in `/status.model.backend` and as a dashboard banner.
**A mock score is never a trained result.**

---

## 8. Configuration reference

Everything lives in `ai/config.py` (`Settings`, `FALLGUARD_` prefix, `.env` optional,
`extra="ignore"`, cached `get_settings()`, `reload_settings()` for tests).
**No other module reads env vars for tunables.**

| Group | Variables (defaults) |
|---|---|
| General | `ENVIRONMENT=development`, `LOG_LEVEL=INFO`, `LOG_FILE=None`, `LOG_JSON=false` |
| Paths | `DB_PATH=data/fallguard.db`, `MODEL_PATH=models/fallguard_lstm.keras`, `MODEL_METADATA_PATH=…meta.json` |
| Pose | `POSE_MODEL_PATH=…/pose_landmarker_lite.task`, `POSE_NUM_POSES=1`, `POSE_MIN_DETECTION_CONFIDENCE=0.5`, `POSE_MIN_PRESENCE_CONFIDENCE=0.5`, `POSE_MIN_TRACKING_CONFIDENCE=0.5` |
| Low light | `LOW_LIGHT_ENHANCEMENT=true`, `LOW_LIGHT_THRESHOLD=85.0`, `LOW_LIGHT_CLIP_LIMIT=2.0`, `LOW_LIGHT_GAMMA_MAX=1.6` |
| Preprocess | `MIN_LANDMARK_VISIBILITY=0.5`, `ROTATION_NORMALIZATION=true` |
| Sequence | `SEQUENCE_LENGTH=30`, `MAX_MISSING_RATIO=0.5`, `TARGET_FPS=30` |
| Model | `MODEL_BACKEND=keras\|mock`, `LSTM_UNITS=64`, `BILSTM_UNITS=64`, `DROPOUT_RATE=0.3` |
| Event | `CONFIDENCE_THRESHOLD=0.80`, `MIN_FALL_FRAMES=8`, `COOLDOWN_SECONDS=30` |
| Camera | `CAMERA_SOURCE="0"`, `CAMERA_ID=camera_01`, `FRAME_WIDTH=640`, `FRAME_HEIGHT=480`, `ENABLE_MONITOR=false`, `MONITOR_QUEUE_SIZE=2` |
| Privacy | `STORE_RAW_VIDEO=false` (hard invariant) |
| API | `API_HOST=0.0.0.0`, `API_PORT=8000`, `API_KEY=""`, `CORS_ORIGINS=["*"]` |
| Telegram | `TELEGRAM_BOT_TOKEN=None`, `TELEGRAM_CHAT_ID=None`, `TELEGRAM_ENABLED=true`, `TELEGRAM_DRY_RUN=true`, `TELEGRAM_TIMEOUT_SECONDS=10`, `TELEGRAM_MAX_RETRIES=3`, `TELEGRAM_API_BASE=https://api.telegram.org` |
| Training | `BATCH_SIZE=32`, `EPOCHS=20`, `LEARNING_RATE=1e-3`, `VALIDATION_SPLIT=0.2`, `TEST_SPLIT=0.2`, `EARLY_STOPPING_PATIENCE=5`, `RANDOM_SEED=20240917` |
| Augment | `AUGMENT_TRAINING=false`, `AUGMENT_PROBABILITY=0.5`, `AUGMENT_JITTER_STD=0.01`, `AUGMENT_DROPOUT_PROBABILITY=0.3`, `AUGMENT_DROPOUT_MAX_FRAMES=5`, `AUGMENT_DROPOUT_MAX_LANDMARKS=8`, `AUGMENT_SPEED_MIN=0.85`, `AUGMENT_SPEED_MAX=1.15`, `AUGMENT_COPIES=1` |

Cross-field validators reject `test_split + validation_split ≥ 1.0` and
`augment_speed_min > augment_speed_max`.

---

## 9. Datasets & local artefacts

> All of `data/`, `models/`, `reports/` are **git-ignored**. Only placeholders are
> committed. Everything below is reproducible with §13 commands.

### 9.1 CAUCAFall v5 — primary, real (DOI `10.17632/7w7fccy7ky.5`, CC BY 4.0)

| Property | Value |
|---|---|
| Structure | 10 subjects × 10 activities (5 fall, 5 non-fall) = 100 clips |
| Frames | 19,877 total; 6,317 fall (31.8 %) |
| Pose detection | **85.5 %** raw (16,995 frames) → **87.0 %** enhanced (17,300) |
| Lighting | s06 and s08 are **0 lux** (measured 69.6/255 due to camera auto-gain); others 125–210 lux |
| Labels | per-frame timeline from `.txt` annotations; `FALL_LABEL_WINDOW_RATIO=0.5` |
| Processed | `data/processed/caucafall` (202 files) and `caucafall_enhanced` (202 files) |
| Warning | CAUCAFall labels "person on the ground"; metrics are **fallen-state**, not lead time |

### 9.2 UR Fall — external zero-shot test only (University of Rzeszów)

| Property | Value |
|---|---|
| Sequences | 70 camera-0 clips: 30 fall + 40 ADL |
| Frames | 11,936; 1,803 positive (15.1 %) |
| Pose detection | 69.4 % |
| Labels | headerless `sequence, frame, label, +8 sensor floats`; label ∈ `{-1,0,1}` = not-lying / falling / lying |
| Policy | fall sequences positive when raw ∈ `{0,1}`; **ADL forced negative** (deliberate lying is a hard negative) |
| Rule | `role = external_test_only` — **never trained on, never used to tune a threshold** |

### 9.3 Synthetic data (pipeline smoke only)

18 rendered recordings + per-frame labels → `data/processed/synthetic` (36 files);
19 `.avi` files in `data/samples/clips` (18 scenarios + a room reference). Every report derived from them is prefixed
`SYNTHETIC_` and embeds a "not a benchmark" note. Provenance is derived from `group_id`s,
never from the directory path.

---

## 10. Models & measured results

### 10.1 Checkpoints present

| File | Params | Role |
|---|---:|---|
| `models/fallguard_lstm.keras` | 56,453 | **shipped default**, synthetic-trained, lets a fresh clone run |
| `models/caucafall_lstm.keras` | 56,453 | real baseline, raw corpus |
| `models/caucafall_bilstm.keras` | 112,261 | real BiLSTM, raw corpus |
| `models/caucafall_lstm_v2.keras` | 56,453 | **promoted**: enhanced corpus, serving threshold **0.90** (`threshold_source=validation_best_f1`) |
| `models/cv_caucafall/fold{0..4}_{baseline_lstm,augmented_lstm,augmented_bilstm}.keras` | — | 15 per-fold checkpoints + sidecars for the external test |
| `models/cv_caucafall_enhanced/…` | — | the same 15 on the enhanced corpus; separate directory so the raw CV artefacts stay reproducible |

Each `.keras` **must** ship with its `.meta.json`. `FallPredictor` refuses to serve on a
`feature_spec_version`, `feature_dim` or `sequence_length` mismatch (`ModelContractError`).
The sidecar also stores the serving threshold, split composition, hyperparameters and
measured metrics.

### 10.2 Single group-disjoint split (CAUCAFall, raw corpus)

Split: train s02/s03/s04/s05/s08/s09 (1,020 windows) · val s06/s10 (413) · test s01/s07
(310); window 30, stride 10.

| model | accuracy | precision | recall | F1 | specificity | CM |
|---|---:|---:|---:|---:|---:|---|
| LSTM, thr 0.80 | 0.9710 | 0.9643 | 0.9310 | **0.9474** | 0.9865 | `[[220,3],[6,81]]` |
| BiLSTM, thr 0.80 | 0.9839 | 0.9767 | 0.9655 | **0.9711** | 0.9910 | `[[221,2],[3,84]]` |

⚠ These rest on two well-lit test subjects. **Quote the 5-fold numbers instead.**

### 10.3 5-fold Leave-2-Subjects-Out (all 10 subjects, `caucafall_5fold_cv.{json,md}`)

Seed 20240917; 5 folds × (6 train / 2 val / 2 test); every subject held out exactly once;
threshold = best F1 on that fold's validation split, applied unchanged to test; 40 epochs;
934 s on CPU.

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.9324 ± 0.0483 | 0.9346 ± 0.0541 | 0.8583 ± 0.1602 | **0.8832 ± 0.0967** | 0.9667 ± 0.0296 | 0.9730 ± 0.0228 | 0.9337 ± 0.0489 |
| + aug LSTM | 0.9287 ± 0.0448 | 0.9313 ± 0.0479 | 0.8507 ± 0.1673 | 0.8755 ± 0.0980 | 0.9639 ± 0.0292 | 0.9732 ± 0.0242 | 0.9355 ± 0.0505 |
| + aug BiLSTM | 0.9234 ± 0.0464 | 0.9148 ± 0.0698 | 0.8619 ± 0.1717 | 0.8718 ± 0.0960 | 0.9501 ± 0.0508 | 0.9752 ± 0.0240 | 0.9447 ± 0.0481 |

- Fold 2 (test s08+s03) is hard for every model: F1 0.686–0.709, recall 0.52–0.55,
  precision 1.00. s08 is a 0-lux subject.
- Augmentation gives **no measurable gain** → default **off**.
- ROC-AUC stays 0.973–0.975 while F1 varies → threshold sensitivity, not ranking failure.

**Enhanced-corpus run (same seed/folds/protocol; `caucafall_enhanced_5fold_cv.{json,md}`,
307 s).** Fold assignment and window counts are identical to the raw run, so only the
landmark input changed. Baseline LSTM:

| corpus | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 0.9324 ± 0.0483 | 0.9346 ± 0.0541 | 0.8583 ± 0.1602 | 0.8832 ± 0.0967 | 0.9667 ± 0.0296 | 0.9730 ± 0.0228 | 0.9337 ± 0.0489 |
| **enhanced** | **0.9404 ± 0.0399** | 0.9304 ± 0.0380 | **0.8854 ± 0.1422** | **0.8990 ± 0.0812** | 0.9650 ± 0.0258 | **0.9805 ± 0.0200** | **0.9503 ± 0.0431** |
| Δ | +0.80 pp | −0.42 pp | **+2.71 pp** | **+1.58 pp** | −0.17 pp | +0.75 pp | +1.66 pp |

Fold 2, raw → enhanced: baseline F1 0.7086 → **0.7391** (recall 0.5487 → 0.6018, precision
1.0000 → 0.9577); +aug LSTM 0.6860 → 0.7459; +aug BiLSTM 0.6936 → **0.7872** (recall
0.5310 → 0.6549). Per subject, baseline s08 recall 0.4921 → **0.6190**, s06 recall
0.7692 → **0.9846**. The well-lit folds barely move (fold 0 0.9527 → 0.9456, fold 3
0.9508 → 0.9399, fold 4 0.9574 → 0.9570), so the gain is concentrated in the dark subjects
— consistent with the enhancement mechanism, not a global threshold artefact.
Caveat: each run picks its own per-fold validation threshold, so this compares pipelines,
not a pure input ablation; ROC-AUC/PR-AUC (threshold-free) also improve.

### 10.4 Promoted checkpoint (`caucafall_lstm_v2`)

- Threshold **0.90** chosen on validation only (val F1 0.9158, precision 0.9921, recall 0.8503).
- Test scored once at 0.90: accuracy 0.9806, precision 0.9880, recall 0.9425,
  **F1 0.9647**, CM `[[222,1],[5,82]]`.
- The sidecar also records a threshold-0.80 evaluation (F1 0.9591) — do not confuse the two.

### 10.5 Low-light enhancement A/B (`lowlight_ab_t85.md`)

| Group | Clips | OFF pose rate | ON pose rate | Δ |
|---|---:|---:|---:|---:|
| s06+s08 (0 lux), **fall** | 10 | 0.6025 | **0.7338** | **+13.12 pp** |
| s06+s08 (0 lux), non-fall | 10 | 0.7288 | 0.7505 | +2.17 pp |
| s05+s09 (127–128 lux) | 20 | 0.9032 | 0.9016 | −0.16 pp |
| s01 (210 lux control) | 10 | 0.9142 | 0.9142 | 0.00 pp |

Threshold moved from 60 → **85** because the "0 lux" clips measure 69.6/255. Cost ≈ 3.5 ms/
frame. Enhancement is therefore **on by default**.

### 10.6 Train/serve parity (`lowlight_parity_s06/s08`)

| Subject | Original recall | Enhanced recall | Δ |
|---|---:|---:|---:|
| s06 (0 lux) | 0.7692 | **0.8308** | +6.15 pp |
| s08 (0 lux) | 0.4921 | **0.6349** | +14.29 pp |

Enhanced features are *better*, not merely more numerous — hence the promoted checkpoint is
trained on the enhanced corpus.

### 10.7 UR Fall zero-shot (never trained/tuned on)

Primary policy = falling+lying:

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.7677 ± 0.1056 | 0.3352 | 0.2887 | **0.2687 ± 0.0525** | 0.8434 | 0.6133 ± 0.0417 | 0.2839 |
| + aug LSTM | 0.7716 ± 0.1080 | 0.3477 | 0.2915 | 0.2830 ± 0.0666 | 0.8474 | 0.6336 ± 0.0198 | 0.3331 |
| + aug BiLSTM | 0.7581 ± 0.1229 | 0.3467 | 0.3465 | **0.3018 ± 0.0478** | 0.8231 | 0.6370 ± 0.0409 | 0.3314 |

Lying-only policy is reported too: F1 0.326–0.360, ROC-AUC 0.81–0.85. The ranking is not
broken; the operating point and label definition shift. This is a **large, honest domain
shift** and the top open problem.

### 10.8 Real CPU benchmark (`benchmark_real_cpu.json`)

400 real CAUCAFall frames, `caucafall_lstm_v2.keras`, low light on: **6.84 FPS**
(16-thread CPU, no GPU; repeated runs 5.9–7.4 FPS).

| Stage | Mean | p50 | p95 |
|---|---:|---:|---:|
| pose (MediaPipe) | 49.7 ms | 44.2 ms | 80.1 ms |
| preprocess | 0.7 ms | 0.8 ms | 1.4 ms |
| inference (Keras LSTM, batch 1) | 95.9 ms | 121.1 ms | 193.2 ms |
| **total** | **146.3 ms** | 159.6 ms | 255.6 ms |

Inference dominates due to batch-1 framework overhead. Enough for a ~1 s detection window;
not for smooth video.

---

## 11. Design principles & invariants

1. **A prediction is not an alert.** Threshold + 8 consecutive windows + 30 s cooldown.
2. **Pose dropouts are preserved, not hidden.** No-person frames become a zero vector with
   `present=0`; they are never skipped (skipping would compress real time).
3. **Train/serve parity by construction.** Training and inference import the same
   `PosePreprocessor`; low-light enhancement lives inside the estimator's `process()` so
   ingestion and serving share one path.
4. **Group-disjoint splitting.** Whole recordings are assigned by hash `(seed, group_id)`.
   Random window splitting is a documented, pinned failure mode.
5. **Refuse to invent numbers.** Empty or single-class test split → non-zero exit (code 2).
   Synthetic artefacts are prefixed `SYNTHETIC_` with an embedded note. Provenance comes
   from `group_id`s, not paths.
6. **Privacy by dataflow.** Raw frames exist only in memory; only transient landmarks and
   event metadata persist. No face/identity recognition. Dashboard draws a skeleton, never
   footage.
7. **One-way dependency.** `backend → ai`. `ai` has zero knowledge of HTTP/Telegram/SQLite.
8. **Persist before alerting.** An alert failure never loses an event.
9. **One config surface.** Every tunable in `ai/config.py`; no stray `os.environ` reads.
10. **Deterministic tests.** Seeds for Python/numpy/TF, `enable_op_determinism()`, injected
    clocks, no network, no GPU, no checkpoint required (`FALLGUARD_MODEL_BACKEND=mock`).

---

## 12. Coding conventions

- **Value objects:** `@dataclass(frozen=True, slots=True)`; mutable ones use `slots=True`.
- **Typing:** strict; `X | None`, `Literal`, `Final` for constants; pydantic `after`
  validators for cross-field rules.
- **Logging:** `get_logger(name)` → `fallguard.<name>`; console, optional rotating file,
  optional JSON. `SecretRedactionFilter` masks bot tokens, chat ids, `*_TOKEN/_SECRET/
  _PASSWORD` assignments in messages, args and exception text. Tests assert a token never
  appears in logs.
- **Model serving contract:** `.meta.json` sidecar is mandatory for a trustworthy load;
  mismatch raises `ModelContractError` rather than serving the wrong shape.
- **Evaluation honesty:** `compute_metrics` raises on empty input; evaluators exit non-zero
  when a split is degenerate.
- **No `TODO`/`FIXME` comments exist in the codebase.** The backlog lives in
  `IMPLEMENTATION_STATUS.md` and §14 here.

---

## 13. Testing & runbook

### 13.1 Tests

| Suite | Count | Command | Time |
|---|---:|---|---:|
| Fast (default, `-m "not slow"`) | 554 | `./run.sh test` or `.venv/bin/python -m pytest -q` | ≈ 79 s |
| Slow (`-m slow`) | 11 | `.venv/bin/python -m pytest -m slow -q` | ≈ 101 s |
| Total collected | 567 (473 unit + 94 integration) | `pytest --collect-only -q` | ~14 s |

No GPU, network, dataset download or real checkpoint is required: tests use
`FALLGUARD_MODEL_BACKEND=mock`, in-process tiny Keras models, a stub pose estimator in
`tests/conftest.py`, and hand-built CAUCAFall/UR Fall fixtures.

### 13.2 `run.sh` subcommands (all present)

```
setup demo demo-backup test backend dashboard both
train evaluate sample-data extract
caucafall-download caucafall caucafall-evaluate caucafall-cv
lowlight-ab lowlight-parity promote
urfall-download urfall cross-dataset
tune compare benchmark test-telegram
```

### 13.3 Copy-paste commands

```bash
./run.sh setup        # venv + deps + MediaPipe asset + .env
./run.sh demo         # offline end-to-end, no camera/dataset/checkpoint
./run.sh demo-backup  # defense fallback: promoted checkpoint + recorded clip
./run.sh test         # 556 fast tests

./run.sh backend      # API :8000 (docs /docs)
./run.sh dashboard    # Streamlit :8501
./run.sh both

# Synthetic smoke checkpoint
python scripts/generate_sample_data.py --clear --check-detection
python scripts/train.py --synthetic --epochs 150
python scripts/evaluate.py

# CAUCAFall v5 → train → per-subject evaluation
./run.sh caucafall-download
./run.sh caucafall
python scripts/train.py --data data/processed/caucafall --architecture lstm   --epochs 60 --output models/caucafall_lstm.keras
python scripts/train.py --data data/processed/caucafall --architecture bilstm --epochs 60 --output models/caucafall_bilstm.keras
./run.sh caucafall-evaluate --data data/processed/caucafall \
  --model lstm=models/caucafall_lstm.keras --model bilstm=models/caucafall_bilstm.keras \
  --output reports/caucafall_evaluation.json

# 5-fold CV + zero-shot external test
./run.sh caucafall-cv --save-models models/cv_caucafall
./run.sh urfall-download && ./run.sh urfall
./run.sh cross-dataset

# Promotion (validation-selected threshold written into the sidecar)
./run.sh promote --architecture lstm --epochs 60 --output models/caucafall_lstm_v2.keras

# Measurement
./run.sh lowlight-ab --data data/raw/caucafall/extracted
./run.sh lowlight-parity --data data/processed/caucafall
./run.sh benchmark --source data/raw/benchmarks/caucafall_400f.avi --backend keras
./run.sh test-telegram          # dry-run; add --send for a live message
```

**Environment note:** `python` is not on `PATH`. Inside `run.sh` the venv is activated; in a
raw shell use `.venv/bin/python`.

---

## 14. Known limitations, risks and backlog

| Item | State |
|---|---|
| **Domain shift (UR Fall)** | **OPEN, highest value.** Zero-shot F1 0.27–0.30 vs 0.88 in-domain; precision collapses on UR Fall's deliberate-lying ADL. Fixing needs domain adaptation or multi-dataset training **while keeping a genuinely untouched external split**. |
| **Night-time recall** | **Partly addressed.** Low-light enhancement lifts dark-clip pose detection 60.25 % → 73.38 %, and enhanced-corpus CV lifts baseline F1 0.8832 → 0.8990 with s08 recall 0.4921 → 0.6190. Fold 2 is still the worst fold (F1 ≈ 0.74). Next lever: IR/near-IR. |
| Benchmark breadth | **Addressed.** 5-fold Leave-2-Subjects-Out over all 10 subjects + UR Fall external test. |
| Production operating point | Tooling exists (`tune`, `promote`); the *policy* choice needs the operator's false-alarm vs missed-fall cost ratio. |
| Serving checkpoint | **Addressed.** `models/caucafall_lstm_v2.keras` (threshold 0.90); the shipped default remains the synthetic checkpoint so a fresh clone runs. |
| Telegram live delivery | **Blocked** — no bot token/chat id in this environment; needs `FALLGUARD_TELEGRAM_DRY_RUN=false` + credentials. |
| Real-camera validation / soak test | **Missing** — no camera in the dev environment; a real-clip CPU benchmark exists. |
| Camera monitor | Works, off by default, bounded queue, counters exposed; **not load-tested on real hardware**, single camera only. |
| Auth / CORS | **Addressed (opt-in)** via `FALLGUARD_API_KEY` + `FALLGUARD_CORS_ORIGINS`; defaults remain open for local dev. |
| Event retention / audit | **Addressed (partial)** — `updated_at` + `event_audit_log` + `/events/{id}/audit`; retention is row-count only (no time policy). |
| Second alert channel | **Absent** — Telegram is a single point of failure. |
| Log → metrics pipeline | Formatter exists; exporter not built. |
| BiLSTM streaming | BiLSTM is **not** frame-streamable (needs the whole window) → LSTM is the serving default. |
| `uvicorn --workers > 1` | **Wrong** here: each worker would open its own camera and hold a partial window. |

### Recommended next steps (ordered)

1. **Close the UR Fall domain gap** — multi-dataset training with UR Fall ADL kept as a
   held-out hard-negative set, or unsupervised domain adaptation. Re-report honestly.
2. **Recover dark-subject recall in-model** — the enhanced-corpus 5-fold run already moved
   baseline F1 0.8832 → 0.8990 and s08 recall 0.4921 → 0.6190, but fold 2 is still worst.
   Next lever: IR/near-IR pose model or more dark training data.
3. **Validate live** — real camera soak test + a live Telegram delivery, then a second
   alert channel and time-based retention.
4. **Rehearse the human loop** — who is alerted, who verifies, caregiver ack confirmation
   in the dashboard.

---

## 15. Documentation map

| Question | Read |
|---|---|
| What is required and why? | `PRD.md` (+ Vietnamese source `docs/prd-source-vi.md`) |
| How was it planned, which assumptions? | `IMPLEMENTATION_PLAN.md` (A1–A14) |
| What is done / measured / blocked? | `IMPLEMENTATION_STATUS.md` |
| How do I install and run it? | `README.md`, `Use.md` (Vietnamese), `run.sh` |
| How does the pipeline work internally? | `docs/architecture.md`, `docs/model.md` |
| Dataset download → ingest → evaluation detail | `docs/DATASET_PIPELINE.md` |
| Endpoint contracts and examples | `docs/api.md` |
| Test strategy and fixtures | `docs/testing.md` |
| Deployment, ports, systemd/containers | `docs/deployment.md` |
| Privacy model and enforcement | `docs/privacy.md` |
| Checkpoint contract and promotion | `models/README.md` |
| What changed in Phases 1–2 and how it was verified | `handover-brief-context.md` |

---

## 16. Glossary

| Term | Meaning here |
|---|---|
| **Window** | A `(30,145)` slice of consecutive frames scored as one sample. |
| **Prediction** | `p(fall)` for one window. Not an event. |
| **Event** | A confirmed fall after threshold + consecutive + cooldown. |
| **Group** | A whole recording/subject; the unit of leakage-free splitting. |
| **Pose dropout** | A frame where MediaPipe found no usable skeleton; preserved as zeros. |
| **Density gate** | `max_missing_ratio` — a window with too many dropouts is not scored. |
| **Mock backend** | Zero-parameter kinematic heuristic; for tests/demo, never a benchmark. |
| **Sidecar** | `.meta.json` serving contract next to a `.keras` checkpoint. |
| **SYNTHETIC_** | Report prefix marking pipeline-smoke results, not fall-detection evidence. |
| **0 lux subject** | CAUCAFall s06/s08; camera auto-gain makes them ≈ 69.6/255, not truly black. |
| **Leave-2-Subjects-Out** | CV scheme: 6 train / 2 val / 2 test subjects per fold, all 10 held out once. |

---

## 17. One-paragraph brief (safe to paste into another LLM)

> FallGuard AI is a Python 3.12 prototype that detects possible fall events from a single
> RGB camera without storing video. It extracts 33 MediaPipe landmarks per frame (with
> optional LAB-CLAHE low-light enhancement), normalises them (hip-centred, torso-rotated,
> torso-scaled) into a versioned 145-D feature vector, and feeds a 30-frame sliding window
> to a Keras LSTM (56,453 params; BiLSTM variant 112,261). A fall event is confirmed only
> after `p ≥ 0.80` on 8 consecutive windows, with a 30 s cooldown; events are persisted to
> SQLite (schema v2, WAL, 5,000-row cap, audit log) before a Telegram alert is attempted,
> and surfaced through a FastAPI service and a Streamlit dashboard that draws skeletons,
> never footage. The stack is FastAPI, Streamlit, TensorFlow-CPU/Keras 3, MediaPipe Tasks
> API, OpenCV headless, pydantic-settings and pytest (567 tests: 556 fast + 11 slow). It is
> benchmarked on CAUCAFall v5 (100 clips, 10 subjects, 19,877 frames; 5-fold
> Leave-2-Subjects-Out F1 **0.8832 ± 0.0967**) and tested zero-shot on UR Fall (F1
> **0.269–0.302**), which exposes a large domain-shift weakness. Key invariants: group-
> disjoint splits, train/serve parity, preserved pose gaps, refusal to fabricate metrics,
> one-way `backend → ai` dependency, and no raw-frame persistence. It is **not a medical
> device** and every alert requires human verification.
