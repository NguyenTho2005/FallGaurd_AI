# FallGuard AI — Product Requirements Document (PRD)

**Version:** 1.1
**Status:** Implemented prototype (MVP complete, no real-dataset benchmark yet)
**Last updated:** 2026-11-29
**Owner:** FallGuard AI project team

> **Source documents.** This PRD is the engineering-facing specification, synthesised from
> [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md), [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md)
> and the six documents in [`docs/`](docs/). The original Vietnamese requirements and
> project-plan document is preserved verbatim at
> [`docs/prd-source-vi.md`](docs/prd-source-vi.md); where the two differ, the implemented
> behaviour described here (and pinned by tests) is authoritative.

---

## 1. Problem Statement

Older adults — especially those living alone or requiring regular care — can fall and remain
undetected for hours. The consequences of a long lie (dehydration, pressure injury, shock)
are often more dangerous than the fall itself. Existing mitigations each have a gap:

| Approach | Limitation |
|---|---|
| Continuous human supervision | Expensive, unsustainable, privacy-invasive |
| Wearable pendant / smartwatch | Must be worn and charged; frequently forgotten; stigmatising |
| Passive CCTV | Generates footage nobody watches in real time; stores sensitive imagery |
| Existing camera analytics | Usually cloud-based, identity-aware, and video-retaining |

FallGuard AI explores a different trade-off: **a camera that never keeps the video**. A
33-point skeleton is extracted per frame, the skeleton sequence is classified by a recurrent
neural network, and only *event metadata* (time, camera, confidence, status) is persisted. A
confirmed event produces a Telegram alert for a human to verify.

**A prediction is not an alert.** A single high-confidence frame is never enough: the system
requires a sustained run of above-threshold windows before it notifies anyone.

### 1.1 Canonical medical disclaimer (must be preserved verbatim in user-facing outputs)

> **FallGuard AI is a prototype that detects *possible* fall events from camera pose data.
> It is not a medical device, it does not diagnose injuries or medical conditions, and it
> must not replace emergency services or human supervision. A notification is a prompt to
> check on a person, not a clinical assessment. Always verify an alert manually.**

This disclaimer is embedded in Telegram alert messages (`backend/alerts/formatter.py`), the
Streamlit privacy panel (`frontend/streamlit_app.py`), the `/status` privacy block, and the
report artefacts.

---

## 2. Goals and Non-Goals

### 2.1 Goals (MVP)

1. Detect *possible* fall events from a single camera in near real time.
2. Prefer skeleton features over imagery so that raw video never has to be stored.
3. Require temporal confirmation before alerting, to suppress single-frame false alarms.
4. Deliver an alert to a caregiver through a channel that needs no custom app (Telegram).
5. Provide a dashboard showing system status, live prediction, skeleton view and event history.
6. Produce honest evaluation artefacts: accuracy, precision, recall, F1, confusion matrix —
   and refuse to print a number that was not measured.
7. Be reproducible on a CPU-only machine, with no GPU, no network and no checkpoint required
   to run the test suite.

### 2.2 Non-Goals (explicitly out of scope)

- Medical diagnosis, triage, injury assessment or clinical decision support.
- Face recognition, identity recognition, or any biometric identification.
- Long-term video retention, cloud video upload, or footage export.
- Multi-camera orchestration, multi-tenant deployment, or hospital-scale rollout.
- A production emergency-dispatch integration.
- Mobile applications, SMS gateways and React front-ends (roadmap only).
- Claiming benchmark performance from synthetic data.

---

## 3. Users and Use Cases

| Persona | Need | Interaction with FallGuard AI |
|---|---|---|
| Older adult (protected person) | Unobtrusive monitoring without a worn device | None; never asked to operate software |
| Family member / caregiver (**primary user**) | Fast notification when something may be wrong | Receives Telegram alerts; verifies manually |
| Care worker | Oversight of several rooms/people | Reads the dashboard event history (multi-camera is roadmap) |
| System administrator | Know the system is alive and configured | `/health`, `/status`, dashboard status panel |
| Developer / researcher | A testable, reproducible prototype | CLI scripts, pytest suite, docs |

Primary flow:

```
camera frame → pose landmarks → 145-D features → 30-frame window
→ p(fall) → temporal confirmation → event persisted → Telegram alert
→ caregiver checks on the person → acknowledges in the dashboard
```

---

## 4. Scope

### 4.1 In scope (implemented)

- Webcam, video-file and synthetic frame sources (`FALLGUARD_CAMERA_SOURCE`).
- MediaPipe Tasks-API pose estimation: 33 landmarks × `[x, y, z, visibility]`.
- Visibility-aware normalisation: hip-centred translation, torso-axis rotation, torso-length
  scaling, plus 12 kinematic descriptors → a versioned **145-D** feature vector.
- A ring buffer with gap preservation and a density gate; a 30-frame (~1 s) window.
- LSTM baseline and BiLSTM variant, trained with Keras 3 on CPU.
- A deterministic mock backend so the whole system runs with no checkpoint.
- Event confirmation state machine: confidence threshold → consecutive frames → cooldown.
- SQLite event store (WAL, thread-safe, bounded), persist-then-alert ordering.
- Telegram transport with dry-run default, retry/backoff and credential redaction.
- FastAPI service with six endpoints and a Streamlit dashboard.
- Training/evaluation tooling, synthetic sample generation, an offline demo.
- A 556-test suite plus 11 slow tests (no GPU, no network, no checkpoint and no dataset required).

### 4.2 Out of scope (see §2.2), with the closest implemented substitute

| Out of scope | What exists instead |
|---|---|
| Multi-camera | One camera per process; `camera_id` is carried through every event |
| SMS / e-mail / siren | Telegram only; documented as a single point of failure |
| Production auth | None; documented as a blocker for untrusted networks |
| Video retention | Deliberately impossible: no code path writes frames |
| Real-dataset benchmark | Tooling is ready; no licensed dataset has been supplied yet |

---

## 5. Functional Requirements

Priority: **M** = must-have for the MVP, **S** = should-have, **C** = could-have (roadmap).

| ID | Requirement | Priority | Status | Implementation |
|---|---|---|---|---|
| FR-01 | Ingest frames from webcam, RTSP/HTTP URL or video file | M | ✅ | `ai/sources/video_source.py` |
| FR-02 | Detect whether a person is present | M | ✅ | MediaPipe pose result / `PoseFrame \| None` |
| FR-03 | Extract 33 pose landmarks with visibility | M | ✅ | `ai/pose/pose_estimator.py` |
| FR-04 | Normalise landmarks against translation, rotation and scale | M | ✅ | `ai/preprocessing/pose_normalizer.py` |
| FR-05 | Build a temporal sequence window, preserving dropouts | M | ✅ | `ai/inference/sequence_buffer.py` |
| FR-06 | Classify a window as `FALL` / `NORMAL` with a probability | M | ✅ | `ai/models/lstm.py`, `predictor.py` |
| FR-07 | Expose the confidence score | M | ✅ | `/predict`, `/status`, dashboard |
| FR-08 | Confirm a fall *event* only after temporal evidence | M | ✅ | `ai/inference/fall_detector.py` |
| FR-09 | Send an alert to a caregiver | M | ✅ | `backend/alerts/telegram.py` (dry-run default) |
| FR-10 | Persist event history | M | ✅ | `backend/database/repository.py` (SQLite) |
| FR-11 | Dashboard with system, camera, model and pipeline status | M | ✅ | `frontend/streamlit_app.py` |
| FR-12 | Event detail: timestamp, confidence, status, acknowledgement | S | ✅ | `/events/{id}`, `PATCH /events/{id}` |
| FR-13 | Multiple cameras | C | ❌ | Single camera per process |
| FR-14 | SMS alert | C | ❌ | Telegram only |
| FR-15 | Mobile app | C | ❌ | Streamlit web dashboard |
| FR-16 | Event analytics / counters | S | ✅ | `/status`, repository summary |
| FR-17 | Privacy mode: skeleton only, no footage | M | ✅ | `/pose/latest`, `frontend/live_pose.py` |
| FR-18 | System health endpoint with no I/O | S | ✅ | `GET /health` |
| FR-19 | Video → landmark extraction CLI | S | ✅ | `scripts/extract_landmarks.py` |
| FR-20 | Validation-only threshold tuning CLI | S | ✅ | `scripts/tune_threshold.py` |
| FR-21 | Architecture comparison (LSTM vs BiLSTM) CLI | S | ✅ | `scripts/compare_models.py` |
| FR-22 | FPS / per-stage latency benchmark | S | ✅ | `scripts/benchmark.py` |
| FR-23 | Telegram live-delivery verification CLI | S | ✅ | `scripts/test_telegram.py` |

### 5.1 Event confirmation semantics (FR-08)

An alert requires **all** of the following:

1. `p(fall) ≥ CONFIDENCE_THRESHOLD` (default **0.80**) on a *ready* window, and
2. that condition on `MIN_FALL_FRAMES` (default **8**) **consecutive** windows, and
3. no active cooldown (`COOLDOWN_SECONDS`, default **30 s**).

A single `p = 0.99` frame never alerts. A pose dropout resets the run instead of counting as
evidence. After a confirmed event the run resets, so a second event needs its own evidence.

### 5.2 Data ingestion semantics (FR-19)

`scripts/extract_landmarks.py` converts videos into the `.npy` + JSON-sidecar format consumed
by `scripts/train.py --data` and `scripts/evaluate.py`:

- **Manifest mode** (`--manifest file.csv|file.json`): `video_path, label, group_id,
  fall_start_frame?, fall_end_frame?`.
- **Folder mode** (`--videos DIR`): label from folder names or `--label`, `group_id` from the
  file stem or `--group-regex`.
- One `PoseFrame` per decoded frame (missing poses become zero vectors with `visibility = 0`),
  so `fall_start_frame` / `fall_end_frame` stay aligned with the source clip.
- `group_id` identifies a subject/recording and is what group-disjoint splitting uses.
- Only landmarks are written. No frame or image is ever persisted.

---

## 6. Non-Functional Requirements

| ID | Area | Requirement | Target | Status |
|---|---|---|---|---|
| NFR-01 | Performance | Near-real-time processing on a demo laptop (CPU) | ≥ 10 FPS at 640×480 | ✅ ~8–30 FPS measured, MediaPipe-bound |
| NFR-02 | Latency | Alert after event confirmation | ≤ 5 s | ✅ pipeline latency + Telegram call |
| NFR-03 | Accuracy | F1 on a **real** held-out test split | ≥ 0.90 (stretch) | ✅ 0.9474 LSTM / 0.9711 BiLSTM (CAUCAFall v5, 2 test subjects; dark-subject recall 0.46–0.55) |
| NFR-04 | Privacy | Raw video never stored | always | ✅ enforced; asserted by tests |
| NFR-05 | Security | API authentication | basic | ⛔ not implemented (documented blocker) |
| NFR-06 | Availability | Stable through a demo session | ≥ 95 % | ✅ deterministic lifecycle, no crash-on-frame-error |
| NFR-07 | Usability | Dashboard understandable without training | — | ✅ four panels, explicit limitations |
| NFR-08 | Scalability | Multiple cameras | — | ⛔ out of scope |
| NFR-09 | Maintainability | Modular, one-way dependency `backend → ai` | — | ✅ enforced by structure |
| NFR-10 | Reproducibility | Pinned requirements, setup script, deterministic seeds | — | ✅ `requirements.txt`, `run.sh setup` |
| NFR-11 | Testability | Full suite with no GPU, network or checkpoint | — | ✅ 556 fast + 11 slow |
| NFR-12 | Honesty | Never report a fabricated or mis-attributed metric | always | ✅ refusal paths + provenance tests |

**NFR-03 is met on one dataset, not proven in general.** The real held-out F1 exceeds the
0.90 stretch target on CAUCAFall v5, but that split has only two subjects and both are well
lit; the 0-lux validation subject shows recall 0.46–0.55. Synthetic smoke metrics remain
labelled `SYNTHETIC` in every artefact (see §9).

---

## 7. Privacy and Safety Invariants

These are hard invariants. A change that violates one is a defect, not a trade-off.

1. **No raw video or imagery on disk.** `FALLGUARD_STORE_RAW_VIDEO` is `false` and no code path
   writes frames. The only video writer in the repository belongs to the *synthetic* sample
   generator, which draws a fictional stick figure.
2. **Skeleton-first UI.** `/pose/latest` returns landmark coordinates and connections only. The
   dashboard renders a browser-side canvas skeleton (~10 Hz); it never displays footage.
3. **No face or identity recognition.** No embedding, no face crop, no name, no biometric match.
4. **Metadata-only persistence.** The SQLite `fall_events` table stores event id, timestamp,
   camera id, prediction, confidences, status, window size, source, notification flag and note.
5. **One-way dependency.** `backend → ai` only. `ai/` never imports FastAPI, Telegram, SQLite or
   any HTTP client, so the demo and the API run identical inference code.
6. **Single config source.** Every tunable lives in `ai/config.py` (`Settings`, `FALLGUARD_`
   prefix). Modules never read `os.environ` for a tunable.
7. **Secrets never logged.** `SecretRedactionFilter` masks Telegram tokens and chat ids in
   messages, arguments and exception text. Tokens come from the environment only.
8. **Alert ≠ diagnosis.** Every alert and dashboard panel carries the canonical disclaimer.
9. **Persist before alert.** An alerting outage delays a notification but never loses an event.
10. **Refuse to fabricate.** Empty or single-class evaluation splits exit non-zero and print no
    metric. Provenance is derived from `group_id`s, never from a file path.
11. **Serving-contract stability.** `FEATURE_SPEC_VERSION = "1.0.0"` and the 145-D layout are
    frozen; a checkpoint that disagrees is refused rather than silently served.

---

## 8. System Architecture and API

### 8.1 Dataflow

```
FrameSource (camera | video file | synthetic)
   → BGR ndarray
PoseEstimator (MediaPipe PoseLandmarker, VIDEO mode)
   → PoseFrame | None   (33 × [x, y, z, visibility])
PosePreprocessor
   → (145,) float32 + present flag
SequenceBuffer (ring, gaps preserved, density gate)
   → (30, 145) window
FallPredictor (Keras LSTM/BiLSTM, or deterministic mock)
   → p(fall) ∈ [0, 1]
FallDetector (threshold → consecutive frames → cooldown)
   → FallEvent
InferenceService
   → EventRepository (SQLite, persist first)
   → TelegramAlertSender (alert second, dry-run by default)
FastAPI routes → JSON
Streamlit dashboard (skeleton only)
```

### 8.2 Module boundaries

| Package | Responsibility | May depend on |
|---|---|---|
| `ai/` | pose, preprocessing, models, sequence, detection, training, evaluation | third-party libraries only |
| `backend/` | FastAPI, SQLite store, Telegram transport, service wiring | `ai`, third-party |
| `frontend/` | Streamlit dashboard, live skeleton viewer | `ai` (config only), HTTP to `backend` |
| `scripts/` | CLI entry points | `ai`, `backend` |
| `tests/` | unit, integration, API, slow model tests | all of the above |

### 8.3 REST API summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness. No I/O, never fails slowly. `ok` or `degraded` (pose unavailable). |
| `GET` | `/status` | Model, camera, config, pipeline/detector counters, alerts, privacy posture, monitor counters. |
| `POST` | `/predict` | Score supplied `(33,4)` landmarks (advances state) or re-score the live buffer read-only (409 if not ready). |
| `GET` | `/events` | Newest-first list; `limit ≤ 1000`, `offset`, `camera_id`, `status` filters. |
| `GET` | `/events/{id}` | One event, 404 when unknown. |
| `PATCH` | `/events/{id}` | Acknowledge or mark false-positive (`note` ≤ 500 chars). |
| `GET` | `/pose/latest` | Latest 33 landmarks + connections. Never pixels. 404 before the first pose. |

**Model backend fallback.** If the checkpoint is missing or its contract mismatches, the
service degrades loudly to `MockFallModel` (a kinematic heuristic with 0 learned parameters)
and surfaces `model.backend = "mock"` in `/status` and a dashboard warning. A mock score is
never presented as a trained result.

### 8.4 Configuration (single source: `ai/config.py`)

All tunables are `FALLGUARD_`-prefixed environment variables (optionally from `.env`):

| Setting | Default | Meaning |
|---|---|---|
| `SEQUENCE_LENGTH` | `30` | Frames per window (~1 s at 30 FPS) |
| `CONFIDENCE_THRESHOLD` | `0.80` | Per-window fall probability required |
| `MIN_FALL_FRAMES` | `8` | Consecutive above-threshold windows required |
| `COOLDOWN_SECONDS` | `30` | Lockout after a confirmed event |
| `MAX_MISSING_RATIO` | `0.5` | Highest tolerated share of pose-less frames in a window |
| `MODEL_BACKEND` | `keras` | `keras` or `mock` |
| `ENABLE_MONITOR` | `false` | Run the camera thread inside the API process |
| `MONITOR_QUEUE_SIZE` | `2` | Bounded capture→inference queue; oldest frame dropped on overflow |
| `STORE_RAW_VIDEO` | `false` | Auditable privacy flag; no code path writes frames |
| `TELEGRAM_DRY_RUN` | `true` | Render and log instead of sending |
| `TELEGRAM_BOT_TOKEN` / `_CHAT_ID` | unset | Secrets, environment only |
| `TEST_SPLIT` / `VALIDATION_SPLIT` | `0.2` / `0.2` | Group-level split fractions |
| `RANDOM_SEED` | `20240917` | Seeds splits, numpy, Python and TensorFlow |

---

## 9. Evaluation and Acceptance Criteria

### 9.1 Honesty rules (non-negotiable)

1. Metrics are computed only from predictions actually made on labelled windows.
2. Empty or single-class test/validation splits cause a **non-zero exit**; no number is printed.
3. Provenance is derived from `group_id`s: any group containing `synthetic` marks the whole run
   as synthetic, and every artefact filename is prefixed `SYNTHETIC_`.
4. Splits are **group-disjoint** (whole subjects/recordings), never random windows.
5. A mock-backend result is labelled a heuristic, never a trained model.

### 9.2 Acceptance checklist

| Criterion | Status |
|---|---|
| MediaPipe pose extraction works on real frames | ✅ verified |
| 33 landmarks, versioned 145-D features | ✅ asserted by tests |
| Sequence buffer preserves dropouts | ✅ asserted by tests |
| LSTM and BiLSTM build, train, save, reload | ✅ round-trip verified |
| Serving contract rejects mismatched checkpoints | ✅ `ModelContractError` |
| Event confirmation rejects a single spike | ✅ asserted by tests |
| Event persisted before alert attempted | ✅ asserted by tests |
| Telegram alert renders in dry-run; redaction verified | ✅ live send untested (no credentials) |
| API endpoints behave, including 404/409/422 | ✅ verified with a live server |
| Dashboard renders against a live and an offline backend | ✅ `AppTest` verified |
| No raw video written anywhere | ✅ asserted by tests |
| `python -m compileall` clean | ✅ |
| Fast test suite green | ✅ 556 passed |
| Slow (training) suite green | ✅ 11 passed |
| Real-dataset benchmark reported | ✅ CAUCAFall v5, 100 clips / 10 subjects, group-disjoint split, per-subject tables |
| Cross-validation over every subject | ✅ 5-fold Leave-2-Subjects-Out, F1 0.8832 ± 0.0967 |
| External (cross-dataset) evaluation | ✅ UR Fall zero-shot, F1 0.27–0.30 — reported, not hidden |
| Low-light A/B measured before defaulting on | ✅ +13.1 pp on dark fall clips, lit scenes unchanged |
| Augmentation measured before defaulting on | ✅ no gain in 5-fold CV → stays off |

### 9.3 Measured results

#### Real benchmark — CAUCAFall v5 (CC BY 4.0)

100 clips, 10 subjects, 19,877 frames; split by **subject** into train 6 / val 2 / test 2
(s01, s07 held out); window 30, stride 10, threshold 0.80.

| Model | Params | Accuracy | Precision | Recall | F1 | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| LSTM | 56,453 | 0.9710 | 0.9643 | 0.9310 | 0.9474 | 0.9865 |
| BiLSTM | 112,261 | 0.9839 | 0.9767 | 0.9655 | 0.9711 | 0.9910 |

> **Read the caveat with the table.** The test split is two well-lit subjects. On the 0-lux
> validation subject `caucafall_s06` recall is 0.5538 (LSTM) / 0.4615 (BiLSTM) at precision
> ≥ 0.94 — roughly half the falls are missed in darkness. CAUCAFall labels "person on the
> ground", so these are fallen-state metrics, not lead time. Full tables and the label-mapping
> proof: [`docs/DATASET_PIPELINE.md`](docs/DATASET_PIPELINE.md).

#### Synthetic pipeline validation — *not* a benchmark

Trained LSTM on the held-out **synthetic** test split (74 windows, 18 group-disjoint groups):

| Metric | Value |
|---|---|
| Accuracy | 0.9459 |
| Precision | 0.7143 |
| Recall | 0.7143 |
| F1 | 0.7143 |
| Confusion matrix | `[[65, 2], [2, 5]]` (rows true, columns predicted) |
| Decision threshold | 0.80 |

> **These numbers describe the software pipeline, not fall detection on people.** Precision
> 0.71 implies roughly 2 of 7 alerts would be false, and 2 of 7 falls were missed — the
> dangerous direction for a safety-adjacent tool. The sample is too small for a meaningful
> confidence interval. Do not quote them as performance.

---

## 10. Assumptions

Recorded in [`IMPLEMENTATION_PLAN.md §8`](IMPLEMENTATION_PLAN.md#8-assumptions) and repeated
here because the original requirements document did not settle them. Each is conservative and
reversible through configuration.

| # | Assumption | Rationale | Override |
|---|---|---|---|
| A1 | The supplied task specification is the requirements source. | The PRD was empty at implementation start; refusing to build would deliver nothing. | this document |
| A2 | `SEQUENCE_LENGTH = 30` frames at ~30 FPS ≈ 1 s covers descent + ground contact. | Shortest window that still contains a fall; longer adds latency. | `FALLGUARD_SEQUENCE_LENGTH` |
| A3 | 33 landmarks → 145-D vector (99 xyz + 33 visibility + 12 kinematic + 1 presence). | Keeps every joint while adding discriminative joint angles and hip-drop cues. | `ai/preprocessing/pose_preprocessor.py` |
| A4 | Normalisation = visibility mask → hip-centre translation → torso rotation → torso scaling. | Gives invariance to camera position, tilt and subject size. | `ai/preprocessing/pose_normalizer.py` |
| A5 | Pose-less frames are kept and zero-filled with `present = 0`. | Dropping them would compress real time and hide dropouts. | `FALLGUARD_MAX_MISSING_RATIO` |
| A6 | `THRESHOLD = 0.80`, `MIN_FALL_FRAMES = 8`, `COOLDOWN = 30 s`. | ~0.27 s of sustained evidence, then a lockout: deliberately conservative. | env vars |
| A7 | Two classes only: `FALL` / `NORMAL`. | MVP scope; matches binary confirmation. | — |
| A8 | Binary cross-entropy + sigmoid head. | The confirmation logic needs a probability. | — |
| A9 | MediaPipe Tasks API with a downloaded `.task` asset. | Forced by `mediapipe` 1.x, which removed `mp.solutions`. | `scripts/download_mediapipe_model.py` |
| A10 | SQLite via stdlib `sqlite3`. | Lightweight, zero extra dependency. | `FALLGUARD_DB_PATH` |
| A11 | No face/identity recognition, no raw-video retention, no medical claims. | Hard privacy requirement. | non-negotiable |
| A12 | Metrics are not reported unless produced from real data. | Fabrication is forbidden; synthetic smoke tests are labelled everywhere. | §9 |
| A13 | The camera monitor thread is off by default. | Keeps the API deterministic and testable. | `FALLGUARD_ENABLE_MONITOR=true` |
| A14 | Synthetic demo data is a fictional stick figure, labelled `SYNTHETIC`. | A self-contained demo is required and must not be mistaken for a benchmark. | `scripts/generate_sample_data.py` |

---

## 11. Known Limitations

### The model

- **Real benchmark exists, but it rests on two subjects.** CAUCAFall v5 held-out F1 is
  0.9474 (LSTM) / 0.9711 (BiLSTM) on `caucafall_s01` and `caucafall_s07`, both well lit. The
  validation split shows recall 0.46–0.55 on the 0-lux subject, so treat the aggregate as an
  upper bound. See [`docs/DATASET_PIPELINE.md`](docs/DATASET_PIPELINE.md).
- **Night-time recall collapses.** Pose detection falls to 57–75 % without light, and the
  model then misses roughly half the falls. This is a data problem, not a threshold problem.
- Binary output only: no severity, no recovery, no near-miss class.
- Normalisation assumes a visible torso; heavy occlusion, loose clothing and busy backgrounds
  degrade pose quality. Partial occlusion is flagged, not reconstructed.
- BiLSTM cannot stream frame-by-frame, so it adds window latency and is not the serving default.

### The system

- Alerts depend solely on Telegram — a single point of failure. No SMS, e-mail or siren.
- Single camera, single process. `uvicorn --workers > 1` is wrong: each worker would open the
  camera and hold a partial window.
- **No API authentication**; CORS is `allow_origins=["*"]`. Do not expose to untrusted networks.
- Event retention is a row-count cap, not a time window; no `updated_at`, no acknowledgement
  audit trail.
- CPU throughput is roughly 8–30 FPS at 640×480, bounded by MediaPipe.
- Alert text is English-only.

---

## 12. Roadmap

Ordered by value. Item 1 gates every accuracy claim.

1. **Real dataset → real benchmark.** Ingest a licensed fall dataset (UR Fall, UP-Fall, Le2i or
   self-recorded) with `scripts/extract_landmarks.py`; train; evaluate on an untouched,
   subject-disjoint test split; report per-subject breakdown and the decision threshold.
2. **Threshold tuning against a cost ratio.** Use `scripts/tune_threshold.py` on the validation
   split to choose a recall-first operating point, then re-evaluate once on test.
3. **Raise the recall ceiling.** More fall styles (forward/backward/sideways), temporal
   augmentation, and possibly a second top-down view.
4. **Production hardening.** API authentication or an enforced reverse-proxy requirement;
   narrowed CORS; time-based retention; acknowledgement audit; a second alert channel.
5. **Human-response rehearsal.** Define who is alerted, who checks, and within what time; make a
   missed acknowledgement visible in the dashboard.
6. **Engineering follow-ups.** Live Telegram and webcam validation; load testing against a
   defined throughput budget; multi-camera design.

Phase 2 execution commands (dataset ingestion → training → tuning → live alert) are listed in
[`handover-brief-context.md`](handover-brief-context.md).

---

## 13. Document Map

| Document | Contents |
|---|---|
| [`README.md`](README.md) | Quick start, runbook, project overview |
| [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) | Architecture decisions, phases, assumptions A1–A14 |
| [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) | Done / partial / blocked, measured results, quality gate |
| [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md) | Compact knowledge base for LLM onboarding |
| [`docs/architecture.md`](docs/architecture.md) | Component design and dataflow |
| [`docs/model.md`](docs/model.md) | Features, training, evaluation protocol |
| [`docs/api.md`](docs/api.md) | Endpoint reference |
| [`docs/testing.md`](docs/testing.md) | Test strategy and fixtures |
| [`docs/deployment.md`](docs/deployment.md) | Running, configuration, operational notes |
| [`docs/privacy.md`](docs/privacy.md) | Privacy design and invariants |
| [`docs/prd-source-vi.md`](docs/prd-source-vi.md) | Original Vietnamese requirements + project plan (preserved verbatim) |
