# Implementation Status

**Project:** FallGuard AI — prototype fall-event detection from camera pose data
**Date:** 2026-11-29 (Phase 1 hardening + Phase 2 real-dataset benchmark + Phase 3 low-light / CV / external validation)
**Verdict:** MVP complete and verified end to end, **benchmarked on a real, publicly
licensed dataset, cross-validated over every subject, and tested zero-shot on a second
dataset**. Phase 1 delivered the engineering hardening (provenance bug fix, extraction CLI,
threshold sweep, model comparison, bounded monitor queue, benchmark, Telegram test CLI).
Phase 2 ingested the full **CAUCAFall v5** corpus (100 clips, 10 subjects, 19,877 frames).
Phase 3 answered four questions with measurements rather than opinions:

| Question | Answer |
|---|---|
| Does low-light enhancement help? | **Yes, on dark fall clips** — pose detection 60.25 % → 73.38 % (+13.1 pp), lit scenes unchanged, ~3.5 ms/frame. Now **on by default** at threshold 85 (§5.2). |
| Does skeleton augmentation help? | **No measurable gain** — 5-fold F1 0.8755 vs 0.8832 baseline, well inside the ±0.096 fold spread. Stays **off by default** (§5.3). |
| Does the model generalise across subjects? | **Reasonably** — 5-fold Leave-2-Subjects-Out over all 10 subjects: **F1 0.8832 ± 0.0967**, worst fold 0.7086 (§5.3). |
| Does it generalise across datasets? | **No** — zero-shot UR Fall **F1 0.27–0.30** vs 0.88 in-domain. Reported, not hidden (§5.4). |

The single-split numbers (F1 0.9474 LSTM / 0.9711 BiLSTM) are still in
[§5.1](#51-real-dataset-benchmark--caucafall-v5), but they rest on two well-lit test subjects;
**quote §5.3 and §5.4 instead.**

---

## 0. Source requirements

The detailed specification supplied with the implementation request was used as the
requirements source, and all derived decisions are recorded as assumptions in
[`IMPLEMENTATION_PLAN.md §8](IMPLEMENTATION_PLAN.md#8-assumptions) (A1–A14). The original
Vietnamese source document is preserved at [`docs/prd-source-vi.md`](docs/prd-source-vi.md).

The repository was otherwise bare: no source, no tests, no configuration. This is a
green-field build.

---

## 1. Completed

### Perception

| Item | Notes |
|---|---|
| MediaPipe Pose integration | Tasks API (`PoseLandmarker`), since mediapipe 1.x removed `mp.solutions` |
| 33 landmarks `[x, y, z, visibility]` | Verified on real frames, not just declared |
| Pose asset download script | `scripts/download_mediapipe_model.py`, idempotent, with integrity floor |
| Graceful per-frame failure | `None` frame → warning; never a crash (10 failure modes tested) |
| NaN/inf handling | Neutralised per landmark in the estimator; arrays rejected at the pipeline |
| Monotonic timestamps | Enforced for MediaPipe `VIDEO` mode, so a stalled camera clock cannot error |
| Deterministic resource release | Context manager + idempotent `close()` |
| **Low-light enhancement** | `ai/pose/low_light.py`: LAB-CLAHE + adaptive gamma below a luminance threshold, inside `process()` so ingestion and serving share one path. On by default (threshold 85) after a measured +13.1 pp gain on dark fall clips |

### Preprocessing

| Item | Notes |
|---|---|
| Visibility masking | Configurable threshold; invalid landmarks zeroed after transformation |
| Hip-centred translation | Falls back to shoulder midpoint |
| Torso-axis rotation | Correct sign — verified invariant to camera tilt |
| Torso-length scaling | Falls back to the bounding-box diagonal when hips are lost |
| Two coordinate views | Rotated (LSTM input) and unrotated (kinematic descriptors) — see [why](#why-two-coordinate-views) |
| 145-D feature vector | Versioned layout (`FEATURE_SPEC_VERSION = "1.0.0"`) |
| 12 kinematic descriptors | Hip height, torso lean, joint angles, bounding box, separations |
| Train/serve parity | One `PosePreprocessor` class, asserted by test |
| Graceful degradation | A bad frame becomes a zero vector with `present = 0`, never an exception |

### Sequence & model

| Item | Notes |
|---|---|
| Ring buffer | Configurable `SEQUENCE_LENGTH`; gaps preserved, not closed |
| Density gate | `is_ready` requires a full window **and** missing ratio within limit |
| Correct eviction counters | `poses_in_buffer` tracks the buffer, not the lifetime total |
| LSTM baseline | 56,453 parameters, 30×145 → 1 |
| BiLSTM variant | ~2× parameters; documented as non-streamable, so LSTM is the serving default |
| Checkpoint save/reload | Round trip verified to 1e-5 |
| Metadata sidecar | Serving contract: feature spec, dims, sequence length, metrics, hyperparameters |
| **Contract validation** | A mismatched checkpoint is **refused**, not silently served |
| Inference hardening | Shape mismatch or exception → `0.0` + error log, never a crash |
| Mock backend | Deterministic heuristic, 0 learned parameters, self-described as not a model |

### Training & evaluation

| Item | Notes |
|---|---|
| `.npy` landmark loader | With JSON sidecars for label, group and temporal annotation |
| Video → landmark extraction | On-the-fly MediaPipe decoding |
| Sliding-window builder | Configurable length and stride |
| **Temporal labels** | A window is a fall only if ≥50 % of its frames are fall-annotated |
| **Group-aware splitting** | Whole recordings to splits, deterministic, seeded |
| **Leakage assertion** | Enforced in the trainer; the random-split failure mode is itself a test |
| Class weighting | Inverse frequency, so imbalance does not collapse to one class |
| Callbacks | Early stopping + `ReduceLROnPlateau` (the latter only with a validation split) |
| Determinism | numpy, Python and TensorFlow seeded; op determinism enabled |
| Degenerate-data handling | `InsufficientDataError` with actionable guidance; never a silent bad run |
| Metrics | Accuracy, precision, recall, F1, confusion matrix, per-class report |
| **Refusal to fabricate** | Empty or single-class test split ⇒ exit non-zero, no number printed |
| Provenance | `SYNTHETIC_` prefix and embedded note, derived from the **data**, not the path |
| **Skeleton/temporal augmentation** | Mirror (with L/R index swap), jitter, simulated dropout, 0.85–1.15× speed; **training groups only, after the group split**, guarded by `assert_only_groups`. Off by default |
| **5-fold Leave-2-Subjects-Out CV** | Deterministic folds in `ai/training/cv.py`; every subject held out exactly once; per-fold and `mean ± std` reporting |
| **Zero-shot external evaluation** | UR Fall as an untouched test set; each checkpoint applies its own validation threshold |
| **Promotion** | Validation-selected threshold written into the serving sidecar, test scored once afterwards |

### Event handling

| Item | Notes |
|---|---|
| Three-guard state machine | Threshold → consecutive frames → cooldown |
| Single-spike rejection | One `p = 0.99` never fires (tested) |
| Run reset on interruption | Evidence does not accumulate across a sub-threshold window |
| Run reset after an event | Prevents a second fall being confirmed on fewer frames |
| Missing signal ≠ evidence | An unscorable window resets the run and is counted |
| Injected clock | Cooldown tested deterministically, no sleeping |
| Configurable | `CONFIDENCE_THRESHOLD`, `MIN_FALL_FRAMES`, `COOLDOWN_SECONDS` |

### Backend

| Item | Notes |
|---|---|
| `GET /health` | No I/O, so it never fails slowly |
| `GET /status` | Model, camera, config, counters, alert state, **privacy posture** |
| `POST /predict` | Landmark mode (advances state) and buffer mode (read-only) |
| `GET /events` | Filters, pagination, `total` reflects the filters |
| `GET /events/{id}` | 404 for unknown ids |
| `PATCH /events/{id}` | Acknowledge / false-positive; records an audit row and bumps `updated_at` |
| `GET /events/{id}/audit` | Status-transition history, oldest first, `limit` 1–1000 |
| `GET /pose/latest` | Landmarks only, never pixels |
| Buffer read-only re-score | Polling cannot manufacture events (tested) |
| Lifespan management | Deterministic creation and release |
| Global error handler | Traceback logged, no internals leaked |
| Optional API key | `FALLGUARD_API_KEY` → `X-API-Key`; `/health`, `/` and docs stay public; `OPTIONS` exempt for CORS preflight; constant-time compare; rejections logged |
| CORS | `FALLGUARD_CORS_ORIGINS` (JSON list or CSV); default `["*"]` for the local dashboard |

### Storage

| Item | Notes |
|---|---|
| SQLite repository | Stdlib only, indexed, schema **v2** |
| Thread-safe | One lock; verified with 4 concurrent writers × 20 events |
| Bounded | `max_events` prunes oldest-first |
| Persist-then-alert | Ordering is deliberate and tested |
| Alert-failure honesty | A failed alert leaves the event `detected`, with the reason in `note` |
| Durability | Verified across a process restart |
| Metadata-only export | A test asserts no imagery key can appear |
| Migration | v1 databases gain `updated_at` in place (backfilled from `created_at`), idempotent on reopen |
| Audit trail | `event_audit_log` records every status transition; cascade delete keeps it consistent |

### Alerts & dashboard

| Item | Notes |
|---|---|
| Telegram integration | Token from the environment only; never in source |
| Message format | Time / Camera / Confidence / Status, plus event id and the non-medical notice |
| Dry run by default | No token ⇒ rendered and logged, not sent; `reason` surfaced in `/status` |
| Retry policy | Exponential backoff; 4xx not retried, 429 and 5xx are |
| Credential redaction | Every handler filters tokens, in messages, args and exception text |
| Chat-id masking | Last four characters only |
| Dashboard | Status, live prediction, event history, privacy — all panels verified |
| **Skeleton by default** | browser-side canvas (`frontend/live_pose.py`, ~10 Hz); the UI never shows footage |
| Non-blocking refresh | `st.fragment(run_every=…)` instead of `sleep()` + `rerun()` |
| Acknowledgement | Inline from the history table |
| Offline path | Renders a clear error instead of crashing |

### Tooling, QA & documentation

| Item | Notes |
|---|---|
| `scripts/demo.py` | Offline demo, `DEMO MODE` banner, generates its own clip if needed |
| `scripts/generate_sample_data.py` | 18 synthetic recordings, watermarked, with a detection-rate check |
| `scripts/train.py` | `--synthetic` and `--data`, both architectures |
| `scripts/evaluate.py` | Reports to `reports/`, refuses to fabricate |
| `scripts/extract_landmarks.py` | Manifest/folder video→landmark extraction; per-subject `group_id`, temporal fall spans, landmark-only `.npy`+sidecar output |
| `scripts/tune_threshold.py` | Validation-split-only threshold sweep (0.10–0.95, step 0.05), best-F1 and best-precision@recall, JSON report |
| `scripts/compare_models.py` | LSTM vs BiLSTM on same deterministic split; params/latency/metrics; Markdown + JSON report |
| `scripts/benchmark.py` | FPS + mean/p50/p95/p99 per-stage latency (pose/preprocess/inference/total), mock/keras, synthetic/real tagging |
| `scripts/test_telegram.py` | `[TEST]` alert via `TelegramAlertSender`; dry-run default, `--send` for live, secret redaction in logs |
| `scripts/download_caucafall.py` | Mendeley API → reconstructed `Subject N/<Activity>/` tree; `.avi`+`.txt` only (136 MB, not 8.3 GB); resumable `Range` transfers, retries, size verification, manifest |
| `scripts/prepare_caucafall.py` | CAUCAFall → landmarks: per-frame label timeline from the dataset's own `classes.txt` + YOLO files, exact frame alignment, dropouts kept as zero rows, `manifest.csv` + `ingestion_summary.json` |
| `scripts/evaluate_caucafall.py` | Per-subject held-out report: leakage re-check, three operating points chosen on validation only, per-subject × class tables, LSTM/BiLSTM comparison Markdown + JSON |
| `scripts/cv_caucafall.py` | 5-fold Leave-2-Subjects-Out CV, optional `--save-models` per-fold checkpoints, per-subject and `mean ± std` aggregate report |
| `scripts/ab_low_light.py` | OFF vs ON low-light A/B on real clips: pose-detection rate, luminance, enhanced share, latency |
| `scripts/check_lowlight_parity.py` | Original vs enhanced landmarks scored by the same held-out checkpoint; feature-shift evidence |
| `scripts/download_urfall.py` | Resumable UR Fall RGB + CSV downloader with `Content-Length` verification and manifest |
| `scripts/prepare_urfall.py` | UR Fall → landmarks with `raw_frame_labels` + binary policy, `external_test` role, distinct `group_id`s |
| `scripts/evaluate_cross_dataset.py` | Zero-shot CAUCAFall → UR Fall; two label policies, per-fold and sequence-level outcomes |
| `scripts/promote_model.py` | Final checkpoint on the group-disjoint split + validation-selected threshold written into `.meta.json` |
| Logging | Structured, stderr, optional file + JSON, redaction filter (Telegram secrets **and** `FALLGUARD_API_KEY`/`X-API-Key`) |
| Tests | **556 fast + 11 slow**, no GPU, no network, no checkpoint needed |
| Docs | `README.md` + 8 documents in `docs/` (including [`DATASET_PIPELINE.md`](docs/DATASET_PIPELINE.md)), `models/README.md`, `PRD.md`, `PROJECT_CONTEXT.md`, `handover-brief-context.md`, `Use.md` |
| `.gitignore` | Excludes `.env`, checkpoints, datasets, video, reports |
| `.env.example` | Documented, no credentials |

---

## 2. Partial

| Item | What works | What is missing |
|---|---|---|
| **Model accuracy** | Trained and evaluated on the full real CAUCAFall v5 corpus; single-split held-out F1 0.9474 (LSTM) / 0.9711 (BiLSTM) at threshold 0.80; **5-fold Leave-2-Subjects-Out over all 10 subjects gives F1 0.8832 ± 0.0967** (§5.3) | Fold 2 (test s08+s03) drops to F1 ≈ 0.71 / recall ≈ 0.53. No elderly-specific data, no multi-camera data, no prospective validation |
| **Cross-dataset generalisation** | UR Fall ingested (70 sequences, 11,936 frames) and scored zero-shot by 5 checkpoints (§5.4) | **F1 0.27–0.30 out of domain vs 0.88 in domain.** No domain adaptation, no multi-dataset training. This is the largest open risk |
| **Night-time / 0-lux performance** | Low-light enhancement on by default lifts dark fall-clip pose detection 60.25 % → 73.38 % (§5.2), and the promoted checkpoint is trained on the enhanced corpus for exact train/serve parity (§5.6, §5.7) | Model recall on 0-lux subjects is still the weak point (fold 2, F1 ≈ 0.71) |
| **Camera monitor** | Runs, reconnects with backoff, degrades on failure; bounded capture→inference queue drops oldest frame on lag (`FALLGUARD_MONITOR_QUEUE_SIZE`, default 2) and exposes dropped-frame counters in `/status` | Off by default. Not load-tested with real hardware; no multi-camera support |
| **BiLSTM** | Builds, trains, checkpoints; per-subject comparison report available; included in the 5-fold CV | Not the serving path — it cannot stream frame-by-frame, so it adds window latency |
| **Video → landmarks** | Wired to `scripts/extract_landmarks.py` (CSV/JSON manifest or folder discovery, group_id + temporal span support, landmark-only output) **and** proven on two real corpora (CAUCAFall 100 clips / 19,877 frames / 85.5 %; UR Fall 70 sequences / 11,936 frames / 69.4 %) | Only two datasets; both are lab-style scripted falls |
| **Event retention** | Row-count cap with oldest-first pruning; `updated_at` added in schema v2 | No time-based purge |
| **Event audit** | `event_audit_log` table + `GET /events/{id}/audit`, recording `old_status → new_status`, note and timestamp; cascade delete keeps it consistent | No operator identity attached to a transition (single-operator assumption) |
| **Auth** | `FALLGUARD_API_KEY` → `X-API-Key` on everything except `/health`, `/` and docs; constant-time compare; `OPTIONS` exempt; key redacted from logs | Off by default (empty key). TLS still needs a reverse proxy |
| **CORS** | `FALLGUARD_CORS_ORIGINS` accepts a JSON list or CSV; default `["*"]` for the local dashboard | Operator must set an explicit origin list in production |
| **Structured logs** | Formatter available; Telegram token/chat-id **and** API key redacted | Log-to-metrics pipeline not built |

---

## 3. Blocked

| Item | Why | Unblock |
|---|---|---|
| **Threshold for production** | `./run.sh promote` now writes a validation-selected threshold into the sidecar, but a false-alarm/false-negative **cost ratio** still has to come from the operator | Define the cost ratio, then choose between the promoted 0.90 point and a lower-recall/higher-sensitivity point from `reports/caucafall_evaluation.json` |
| **Telegram delivery test** | No bot token or chat id available | Create a bot via @BotFather, set `FALLGUARD_TELEGRAM_BOT_TOKEN` / `..._CHAT_ID`, `DRY_RUN=false` |
| **Real-camera validation** | No camera in this environment | Attach a camera, run `scripts/demo.py --camera`, then `--max-frames 600` and inspect the drop rate |
| **Load testing** | No production-like target defined | Define fps, camera count and latency budget, then benchmark. A single-stream CPU reference exists: ≈6.8 FPS / 146 ms per frame (§5.5) |
| **Domain adaptation to UR Fall** | Zero-shot F1 0.27–0.30 (§5.4); closing it needs target-domain data or multi-dataset training | Requires a decision on which split stays untouched as external evidence — the current UR Fall test must not be tuned on |
| **Dark-subject recall in-model** | Low-light enhancement fixed the input (pose detection +13.1 pp, §5.2) but fold 2 still shows F1 ≈ 0.71 / recall ≈ 0.53 | Needs IR/near-IR capture, more dark training data, or a pose model trained on dark frames — a data problem, not a tuning problem |

---

## 4. Tests

```text
556 passed, 11 deselected in ~48s      # pytest
 11 passed, 556 deselected in ~101s    # pytest -m slow
```

| Suite | Count | Focus |
|---|---|---|
| `test_preprocessing.py` | 32 | invariance, missing landmarks, degenerate poses, feature layout, scale/rotation invariance of the kinematic block |
| `test_sequence_buffer.py` | 19 | window shape/order, eviction, gap preservation, density policy |
| `test_fall_detector.py` | 18 | threshold, min-frames, cooldown, spike rejection, dropout, run resets |
| `test_models.py` | 27 | LSTM/BiLSTM build, checkpoint round trip, contract rejection, mock determinism |
| `test_alerts.py` | 29 | formatting, dry run, retry/backoff, 4xx no-retry, **token redaction** |
| `test_repository.py` | 20 | CRUD, filters, pagination, pruning, 4-thread concurrency, durability |
| `test_config.py` | 33 | env override, validation, prefixed-variable isolation, paths |
| `test_dataset.py` | 34 | windowing, temporal labels, **group splits, leakage** |
| `test_evaluation.py` | 21 | metric maths, **refusal on empty input**, SYNTHETIC marking |
| `test_pose_and_sources.py` | 34 | asset errors, invalid frames, detector exceptions, camera/video failures, **real MediaPipe when available** |
| `test_frontend_and_logging.py` | 22 | skeleton rendering, formatters, redaction filter (**API key + `X-API-Key`**) |
| `test_pipeline.py` | 19 | frame → event, dropouts, callback faults, NaN landmarks |
| `test_service.py` | 11 | persist-then-alert, failure isolation, monitor lifecycle |
| `test_api.py` | 34 | every endpoint, validation, 404/409/422, restart durability |
| `test_dashboard.py` | 6 | real loopback HTTP, every panel, offline path |
| `test_phase1_scripts.py` | 17 | extraction CLI, threshold sweep, model comparison, benchmark |
| `test_download_caucafall.py` | 22 | filename parsing, tree reconstruction, `.avi`+`.txt` filter, no-frame default |
| `test_prepare_caucafall.py` | 39 | **label mapping (0 = nofall, 1 = fall)**, three filename schemes, frame alignment, dropout preservation, train-loader round trip |
| `test_evaluate_caucafall.py` | 12 | threshold sweep maths, per-subject isolation, single-class subjects, SYNTHETIC marking |
| `test_training_smoke.py` | 8 fast + 1 slow | train → checkpoint → sidecar → reload → serve; **augmentation touches only training groups** |
| `test_low_light.py` | 12 | luminance maths, disabled = strict no-op, dark-frame lift, lazy enhancer on stubbed estimators |
| `test_augmentation.py` | 17 | mirror involution + L/R swap, jitter determinism, dropout bursts, speed resampling, **leakage guard** |
| `test_cv.py` | 11 | every subject held out once, 6/2/2 split, determinism, fold masks, `mean ± std` |
| `test_urfall.py` | 18 | headerless CSV parser, label validation, carry-forward alignment, ADL forced negative, distinct `group_id`s, sidecar contents |
| `test_repository_audit.py` | 10 | `updated_at`, audit ordering, cascade delete, **v1 → v2 in-place migration**, idempotent reopen |
| `test_api_hardening.py` | 15 | API-key 401/200, public paths, CORS origin allow/deny, preflight exemption, audit endpoint |
| `test_cross_dataset.py` | 8 | policy labels, window alignment under both policies, sequence-level metrics, single-class splits |
| `test_promote_model.py` | 4 | threshold grid, best-F1 sweep, tie-breaking, single-class split |
| `test_lowlight_ab.py` | 5 | nearest-rank percentile, aggregation maths, clip discovery, Markdown rendering |
| `test_lowlight_parity.py` | 8 | subject filtering, feature-shift maths (zero-window handling), Markdown rendering |

### Quality gate — all verified

| Check | Result |
|---|---|
| `python -m compileall` | clean |
| Import every module | 0 failures |
| `--help` on every script | exit 0 |
| `pytest` | **556 passed, 11 deselected** (Phase 2 baseline was 447) |
| `pytest -m slow` | 11 passed |
| `./run.sh caucafall-download` | 20,199 files, 135.8 MB, 0 failures after resume |
| `./run.sh caucafall` | 100 clips, 19,877 frames, 85.5 % pose detection, 0 skipped |
| `./run.sh caucafall-cv --save-models` | 5 folds × 3 models, 30 checkpoints, JSON + Markdown |
| `./run.sh lowlight-ab` | threshold-60 no-op and threshold-85 gain both recorded |
| `./run.sh urfall-download` | 72/72 files, 0 failures |
| `./run.sh urfall` | 70 sequences, 11,936 frames, 69.4 % pose detection, 0 skipped |
| `./run.sh cross-dataset` | JSON + Markdown written, 5 checkpoints × 2 policies |
| `./run.sh caucafall-evaluate` | JSON + Markdown written, `dataset_kind = "real"`, leakage re-check clean |
| `uvicorn backend.main:app` | starts; `/health` 200, `/status` correct, `/docs` 200, `/events` 200, `/pose/latest` 404 before any frame |
| API key enabled | `/status` 401 without the header, 200 with it; `/health` and `/` stay public |
| `streamlit run frontend/streamlit_app.py` | starts; health 200; no errors in the log |
| `AppTest` against a **live** server | 0 exceptions; all 8 metrics, 3 subheaders, event table with 1 row and correct columns |
| `AppTest` with the backend **down** | 0 exceptions; clear error, `Backend: OFFLINE` |
| `scripts/demo.py` | 195 frames, 99.5 % pose detection, 1 confirmed event, stored, alert rendered in dry run |
| `scripts/generate_sample_data.py` | 18 recordings, 48–100 % detection per clip |
| `scripts/train.py --synthetic` | checkpoint + sidecar written |
| `scripts/evaluate.py` | 3 report artefacts written |

---

## 5. Metrics

### 5.1 Real-dataset benchmark — CAUCAFall v5

**This is the only section whose numbers describe fall detection on real people.** Dataset:
CAUCAFall v5, DOI `10.17632/7w7fccy7ky.5`, **CC BY 4.0**. Full ingestion and schema proof:
[`docs/DATASET_PIPELINE.md`](docs/DATASET_PIPELINE.md).

#### Corpus

| Metric | Value |
|---|---:|
| Clips | 100 (10 subjects × 10 activities) |
| Decoded frames | 19,877 |
| Fall-annotated frames | 6,317 (31.8 %) |
| Pose detection rate | 85.5 % (16,995 / 19,877) |
| Clips skipped / failed | 0 / 0 |

#### Split — group-disjoint by subject

| Split | Subjects | Windows | Positive rate |
|---|---|---:|---:|
| Train | s02, s03, s04, s05, s08, s09 | 1,020 | 32.2 % |
| Validation | s06, s10 | 413 | 35.6 % |
| Test | s01, s07 | 310 | 28.1 % |

Window 30 frames, stride 10, `FEATURE_SPEC_VERSION = "1.0.0"` (145-D) unchanged. No subject
appears in two splits — asserted in the report, not assumed.

#### Held-out test results (threshold 0.80)

| Model | Params | Accuracy | Precision | Recall | F1 | Specificity | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 56,453 | 0.9710 | 0.9643 | 0.9310 | 0.9474 | 0.9865 | 81 | 3 | 220 | 6 |
| BiLSTM | 112,261 | **0.9839** | **0.9767** | **0.9655** | **0.9711** | 0.9910 | 84 | 2 | 221 | 3 |

Confusion matrices (rows = truth `[non-fall, fall]`, columns = prediction):

```
LSTM    [[220,   3],        BiLSTM  [[221,   2],
         [  6,  81]]                 [  3,  84]]
```

#### Per-subject held-out breakdown (threshold 0.80)

| Model | Subject | Windows | Fall windows | Recall | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|
| LSTM | caucafall_s01 | 140 | 24 | 0.8750 | 0.9130 | 0.8936 |
| LSTM | caucafall_s07 | 170 | 63 | 0.9524 | 0.9836 | 0.9677 |
| BiLSTM | caucafall_s01 | 140 | 24 | 0.9167 | 0.9167 | 0.9167 |
| BiLSTM | caucafall_s07 | 170 | 63 | 0.9841 | 1.0000 | 0.9920 |

#### The result that matters more than the aggregate

The test split happens to hold the two **best-lit** subjects. The validation split holds one
of the two **0-lux** recordings, and there the models are far weaker:

| Model | Subject | Fall windows | Recall | Precision | False negatives |
|---|---|---:|---:|---:|---:|
| LSTM | caucafall_s06 (0 lux) | 65 | **0.5538** | 0.9730 | 29 |
| BiLSTM | caucafall_s06 (0 lux) | 65 | **0.4615** | 0.9375 | 35 |

**In darkness the model misses roughly half the falls.** Precision stays at 0.94–0.97, so
this is a recall failure, not a false-alarm problem. Pose detection on that subject is 74.5 %
against 91–97 % for the lit subjects, and on `caucafall_s08` (also 0 lux) it is 57.0 %. The
aggregate F1 above does not exercise this condition. Quoting it alone would be misleading.

A second honest observation: the **validation-optimal** threshold (0.60, validation F1
0.8977) scores *worse* on test (F1 0.9432) than the default 0.80 (0.9474), because the
validation split is dominated by the dark subject. Both numbers are reported rather than
tuned away.

#### Latency

Per window on CPU via Keras `model.predict()` at batch size 1 — includes framework call
overhead, so it is an **upper bound**: LSTM 139 ms mean / 126 ms p50 / 176 ms p95; BiLSTM
139 / 131 / 170 ms.

#### What this benchmark does *not* show

* Only **two people** in the held-out test split. Per-subject rows matter more than the mean.
* CAUCAFall annotates **"the person is on the ground"**, not "the person is falling". These
  numbers measure fallen-state detection; they are **not** a lead-time or time-to-alert claim.
* One camera angle, one room, ten young volunteers performing scripted falls.
* The shipped default serving checkpoint is still the synthetic one so a fresh clone runs; the
  promoted real checkpoint is `models/caucafall_lstm_v2.keras` (§5.7).

Artefacts: `reports/caucafall_evaluation.{json,md}`,
`reports/caucafall_threshold_sweep.json`, `reports/evaluation_*` (real, unprefixed),
`models/caucafall_*.keras` + `.meta.json` (`dataset.synthetic: false`,
`evaluation.dataset_kind: "real"`).

### 5.2 Low-light enhancement A/B (real clips)

Script: `scripts/ab_low_light.py` → `reports/lowlight_ab*.{json,md}`. The same decoded
frame is passed to two independent `PoseEstimator` instances (OFF and ON); only the
enhancer differs.

**Finding 1 — the default threshold never fires on CAUCAFall's "0 lux" clips.** Their mean
luminance is **69.6/255**, not 0: the camera's auto-gain lifts the signal. At the default
`FALLGUARD_LOW_LIGHT_THRESHOLD=60`, the enhancer touched **0.0 %** of frames on both the
dark subjects and the well-lit control, so detection was identical by construction
(66.54 % vs 66.54 %). Leaving 60 as the default would be honest but ineffective for this
camera, so the default was raised to 85 after the measurements below.

**Finding 2 — at a threshold that actually engages (85), enhancement helps the dark
subjects and leaves the well-lit control untouched:**

| group | clips | frames | mean luminance | frames enhanced | OFF pose rate | ON pose rate | delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| s06 + s08 (0 lux) | 20 | 4,265 | 69.6 | 100 % | 0.6654 | **0.7421** | **+7.67 pp** |
| s01 (210 lux control) | 10 | 1,644 | 101.5 | 0 % | 0.9142 | 0.9142 | 0.00 pp |

Per-clip effects are **mixed**: the largest gains are `s06 Fall left +67.2 pp`,
`s08 Fall left +50.5 pp`, `s08 Pick up object +33.1 pp`; the largest regressions are
`s08 Kneel −10.2 pp`, `s06 Hop −8.6 pp`, `s06 Fall right −7.4 pp`. The aggregate gain is
real but not uniform.

**Latency.** The ON estimator is always measured second, so the raw ON−OFF delta contains
an ~8–9 ms ordering bias: on the well-lit control, where 0 % of frames were enhanced, the
delta was still +8.15 ms. Subtracting that gives an **enhancement cost of ≈3.5 ms/frame**
(11.69 − 8.15). Absolute pose latency was 50.5 ms OFF vs 62.2 ms ON on the dark clips.

**Finding 3 — the gain is concentrated on dark *fall* clips, and the mid-light subjects are
neutral.** Splitting the dark subjects by activity type:

| group | clips | frames | OFF pose rate | ON pose rate | delta |
|---|---:|---:|---:|---:|---:|
| s06+s08, **fall activities** | 10 | 2,141 | 0.6025 | **0.7338** | **+13.12 pp** |
| s06+s08, non-fall activities | 10 | 2,124 | 0.7288 | 0.7505 | +2.17 pp |
| s05+s09 (127–128 lux), all | 20 | 4,328 | 0.9032 | 0.9016 | −0.16 pp |

The moderately lit subjects (`reports/lowlight_ab_midlight.json`) enhance only 6.3 % of
frames and move by −0.16 pp — noise, not a regression.

**Decision:** the default is **`FALLGUARD_LOW_LIGHT_ENHANCEMENT=true`** with
`FALLGUARD_LOW_LIGHT_THRESHOLD=85`. The dark fall-clip gain (+13.1 pp) is large, the lit
controls do not degrade, and the effective cost is ~3.5 ms/frame. `ai/config.py` and
`.env.example` carry this default; set the flag to `false` to restore the exact
pre-enhancement path. Per-clip tables: `reports/lowlight_ab_t85.md`,
`reports/lowlight_ab_midlight.md`; the threshold-60 no-op is kept as evidence in
`reports/lowlight_ab.md`.

---

### 5.3 Five-fold Leave-2-Subjects-Out CV (all 10 subjects)

Script `scripts/cv_caucafall.py`, folds from `ai/training/cv.py`. Seed `20240917`. Each fold
trains on 6 subjects, selects the threshold (best F1) on 2 validation subjects, and scores 2
held-out test subjects. Every subject is held out exactly once — asserted, not assumed.
40 epochs; **934 s** for all 15 fits on CPU. Report: `reports/caucafall_5fold_cv.{json,md}`.

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.9324 ± 0.0483 | 0.9346 ± 0.0541 | 0.8583 ± 0.1602 | **0.8832 ± 0.0967** | 0.9667 ± 0.0296 | 0.9730 ± 0.0228 | 0.9337 ± 0.0489 |
| + augmentation, LSTM | 0.9287 ± 0.0448 | 0.9313 ± 0.0479 | 0.8507 ± 0.1673 | 0.8755 ± 0.0980 | 0.9639 ± 0.0292 | 0.9732 ± 0.0242 | 0.9355 ± 0.0505 |
| + augmentation, BiLSTM | 0.9234 ± 0.0464 | 0.9148 ± 0.0698 | 0.8619 ± 0.1717 | 0.8718 ± 0.0960 | 0.9501 ± 0.0508 | 0.9752 ± 0.0240 | 0.9447 ± 0.0481 |

| fold | test | val | baseline F1 | aug LSTM F1 | aug BiLSTM F1 |
|---:|---|---|---:|---:|---:|
| 0 | s10, s07 | s06, s04 | 0.9527 | 0.9311 | 0.8923 |
| 1 | s06, s04 | s08, s03 | 0.8465 | 0.8750 | 0.8655 |
| 2 | s08, s03 | s02, s09 | 0.7086 | 0.6860 | 0.6936 |
| 3 | s02, s09 | s05, s01 | 0.9508 | 0.9385 | 0.9392 |
| 4 | s05, s01 | s10, s07 | 0.9574 | 0.9468 | 0.9684 |

#### Enhanced corpus — same protocol, same folds, enhanced landmarks

Run on `data/processed/caucafall_enhanced` with the **same seed (`20240917`), 5 folds,
30-frame window, stride 10, 40 epochs** (307 s). The fold assignment and window counts are byte-for-byte
identical to the raw run (verified per fold), so the only changed variable is the landmark
input. Report: `reports/caucafall_enhanced_5fold_cv.{json,md}`.

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM (raw) | 0.9324 ± 0.0483 | 0.9346 ± 0.0541 | 0.8583 ± 0.1602 | 0.8832 ± 0.0967 | 0.9667 ± 0.0296 | 0.9730 ± 0.0228 | 0.9337 ± 0.0489 |
| **baseline LSTM (enhanced)** | **0.9404 ± 0.0399** | 0.9304 ± 0.0380 | **0.8854 ± 0.1422** | **0.8990 ± 0.0812** | 0.9650 ± 0.0258 | **0.9805 ± 0.0200** | **0.9503 ± 0.0431** |
| + aug LSTM (raw) | 0.9287 ± 0.0448 | 0.9313 ± 0.0479 | 0.8507 ± 0.1673 | 0.8755 ± 0.0980 | 0.9639 ± 0.0292 | 0.9732 ± 0.0242 | 0.9355 ± 0.0505 |
| + aug LSTM (enhanced) | 0.9376 ± 0.0438 | 0.9263 ± 0.0511 | 0.8832 ± 0.1379 | 0.8965 ± 0.0828 | 0.9626 ± 0.0325 | 0.9795 ± 0.0181 | 0.9458 ± 0.0432 |
| + aug BiLSTM (raw) | 0.9234 ± 0.0464 | 0.9148 ± 0.0698 | 0.8619 ± 0.1717 | 0.8718 ± 0.0960 | 0.9501 ± 0.0508 | 0.9752 ± 0.0240 | 0.9447 ± 0.0481 |
| + aug BiLSTM (enhanced) | 0.9333 ± 0.0336 | 0.9154 ± 0.0638 | 0.8894 ± 0.1206 | 0.8940 ± 0.0605 | 0.9516 ± 0.0452 | 0.9802 ± 0.0171 | 0.9462 ± 0.0455 |

Baseline LSTM deltas (enhanced − raw): F1 **+1.58 pp**, recall **+2.71 pp**, ROC-AUC
**+0.75 pp**, PR-AUC **+1.66 pp**, accuracy +0.80 pp, precision −0.42 pp, specificity
−0.17 pp. The fold-to-fold spread narrows (F1 std 0.0967 → 0.0812) but remains much larger
than the mean gain, so this is **consistent improvement, not proof of a large effect**.

**Fold 2 (test s08+s03; s08 is 0 lux) — before → after:**

| model | threshold | F1 | recall | precision | ROC-AUC |
|---|---|---:|---:|---:|---:|
| baseline LSTM | 0.75 → 0.90 | 0.7086 → **0.7391** | 0.5487 → **0.6018** | 1.0000 → 0.9577 | 0.9368 → 0.9414 |
| + aug LSTM | 0.75 → 0.65 | 0.6860 → **0.7459** | 0.5221 → **0.6106** | 1.0000 → 0.9583 | 0.9319 → 0.9476 |
| + aug BiLSTM | 0.75 → 0.55 | 0.6936 → **0.7872** | 0.5310 → **0.6549** | 1.0000 → 0.9867 | 0.9313 → 0.9495 |

Per dark subject (baseline LSTM): s08 recall 0.4921 → **0.6190** (F1 0.6596 → 0.7500);
s06 (fold 1) recall 0.7692 → **0.9846** (F1 0.7634 → 0.8828). Fold 1's F1 rises
0.8465 → 0.9134. The well-lit folds barely move (fold 0 0.9527 → 0.9456, fold 3
0.9508 → 0.9399, fold 4 0.9574 → 0.9570, i.e. −0.011…0.000), so the gain is concentrated
where the input was actually dark.

**Caveat:** each run selects its own per-fold validation threshold, so this is a comparison
of *pipelines* (enhanced input + validation-selected threshold), not a pure input ablation.
The threshold-free ROC-AUC/PR-AUC also improve, which is why the ranking is not merely a
threshold artefact.

**Findings.**
* **Fold 2 is the hard fold for every model** (raw F1 ≈ 0.69–0.71; enhanced F1 0.7391–0.7872,
  recall 0.60–0.65). Its test subjects include s08, a 0-lux subject. Enhancement raises the
  fold, but it remains the worst fold by a wide margin — the dark-room gap is reduced, not
  closed. This is why the aggregate mean is ~0.88–0.90 rather than the 0.95 a single lucky
  split reported.
* **Augmentation does not help.** The F1 differences (≤ 0.008) are an order of magnitude
  smaller than the fold-to-fold spread (±0.096), so the honest conclusion is *no measurable
  gain*, and `FALLGUARD_AUGMENT_TRAINING` stays `false`. It remains available via `--augment`
  for a larger corpus. The enhanced run says the same (0.8990 baseline vs 0.8965/+aug LSTM).
* **ROC-AUC is stable (0.973 raw / 0.981 enhanced) while F1 varies**, which is the signature
  of threshold sensitivity rather than a ranking failure. Validation-selected thresholds
  ranged 0.10–0.95.
* Per-fold checkpoints (30 files) live in `models/cv_caucafall/` and are what the UR Fall
  external test scores. The enhanced run writes the same 30 files to
  `models/cv_caucafall_enhanced/`; it never overwrites the raw run's artefacts, so both
  numbers stay reproducible.

---

### 5.4 UR Fall — zero-shot external evaluation

Script `scripts/evaluate_cross_dataset.py`. Report:
`reports/urfall_external_evaluation.{json,md}`.

**Protocol.** UR Fall was never trained on and never used to select a model or a threshold.
Each of the 5 fold checkpoints applies the threshold chosen on its **own CAUCAFall validation
split**. Two label policies are reported from the same `raw_frame_labels`.

**Ingestion (measured).** 72/72 files downloaded (0 failures); 70/70 sequences ingested
(30 fall / 40 ADL); 11,936 frames; 1,803 positive (15.1 %); **69.4 % pose detection**;
0 skipped. Verified label schema: headerless `sequence, frame, label, +8 sensor floats`,
`label ∈ {-1, 0, 1}` = not-lying / falling / lying. ADL sequences are forced negative, which
makes the deliberate lying-down activities **hard negatives**.

**Primary policy — falling + lying** (`mean ± std` over the 5 checkpoints):

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC | fall seqs detected | ADL false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.7677 ± 0.1056 | 0.3352 | 0.2887 | 0.2687 ± 0.0525 | 0.8434 | 0.6133 ± 0.0417 | 0.2839 | 13/30 | 19/40 |
| + aug, LSTM | 0.7716 ± 0.1080 | 0.3477 | 0.2915 | 0.2830 ± 0.0666 | 0.8474 | 0.6336 ± 0.0198 | 0.3331 | 14/30 | 19/40 |
| + aug, BiLSTM | 0.7581 ± 0.1229 | 0.3467 | 0.3465 | 0.3018 ± 0.0478 | 0.8231 | 0.6370 ± 0.0409 | 0.3314 | 16/30 | 21/40 |

**Sensitivity policy — lying only:** F1 0.3264 / 0.3519 / 0.3597, ROC-AUC 0.8134 / 0.8300 /
0.8507. Recall rises (0.56–0.67) because the lying state is longer-lived than the transition.

**Honest reading.** In-domain F1 ≈ 0.88 → cross-domain **0.27–0.30**. Precision is the casualty
(0.93 → 0.34): UR Fall's ADL set contains deliberate lying, which a CAUCAFall-trained model
reads as a fallen state. The ranking transfers much better than the operating point (ROC-AUC
0.61–0.64 under the primary policy, 0.81–0.85 under lying-only), so the gap is a
**domain-shift and label-definition problem, not a broken model**. No UR Fall number was used
to improve the model, and none should be — the moment it is, this stops being an external test.

---

### 5.5 Real CPU benchmark (`reports/benchmark_real_cpu.json`)

`scripts/benchmark.py --source data/raw/benchmarks/caucafall_400f.avi --frames 400 --backend
keras`. The source is 580 real CAUCAFall frames (`PickupobjectS10` + `FallSittingS10`
concatenated), so every frame is a real person in the dataset's own room — no synthetic
frames, no mock backend. Checkpoint: the promoted `models/caucafall_lstm_v2.keras`.

| stage | mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| pose (MediaPipe, low-light enhancement on) | 49.7 ms | 44.2 ms | 80.1 ms | 121.4 ms |
| preprocess (145-D features) | 0.7 ms | 0.8 ms | 1.4 ms | 2.0 ms |
| inference (Keras LSTM, batch 1) | 95.9 ms | 121.1 ms | 193.2 ms | 211.0 ms |
| **total per frame** | **146.3 ms** | 159.6 ms | 255.6 ms | 282.2 ms |

**≈6.8 FPS end-to-end on CPU**, 400 frames measured in 58.5 s.

Read this honestly:

* **Run-to-run variance is real.** Repeated runs on the same machine gave 5.9–7.4 FPS
  (168.7 ms worst, 135.2 ms best) depending on background load and thermals. Treat 6.8 FPS /
  146 ms as the centre, not a guarantee.
* **Inference dominates, not pose.** ~96 ms of 146 ms is a single-window `model.predict()` at
  batch size 1, which is framework call overhead more than maths (the LSTM has 56,453
  params). The pipeline needs one prediction per frame once the buffer is full, so the fix
  for throughput is batching or a TFLite export, not a smaller model.
* **6.8 FPS is enough for fall detection but not for smooth video.** The event machine needs
  a ~1 s window, not 30 FPS; frames are dropped by design when inference lags (bounded queue).
* Absolute numbers are machine-specific (16-thread CPU, no GPU). The ratios are the useful part.

---

### 5.6 Train/serve parity of the low-light enhancer

Enhancement is on by default, so the question "does the model see what it was trained on?"
had to be answered with a measurement rather than an assumption.
`scripts/check_lowlight_parity.py` scores the **original** and the **enhanced** landmarks with
the *same* fold checkpoint, at the threshold that checkpoint selected on its own validation
split. Nothing is re-tuned.

| subject | fold (held out) | input | recall | precision | F1 | mean p(fall) |
|---|---:|---|---:|---:|---:|---:|
| s06 (0 lux) | 1 | original landmarks | 0.7692 | 0.7576 | 0.7634 | 0.2682 |
| s06 (0 lux) | 1 | **enhanced landmarks** | **0.8308** | 0.7200 | 0.7714 | 0.3285 |
| s08 (0 lux) | 2 | original landmarks | 0.4921 | 1.0000 | 0.6596 | 0.4360 |
| s08 (0 lux) | 2 | **enhanced landmarks** | **0.6349** | 0.9302 | 0.7547 | 0.4418 |

* **s06: recall +6.15 pp, F1 +0.81 pp.** **s08: recall +14.29 pp, F1 +9.51 pp.**
* Re-extracting the whole corpus with enhancement on raises pose detection from **85.5 % to
  87.0 %** (`data/processed/caucafall_enhanced/ingestion_summary.json`), with the same 19,877
  frames and the same 6,317 fall frames.
* **Conclusion:** the enhanced features are *better* for the model on dark subjects, not just
  more numerous. The promoted checkpoint is therefore trained on the enhanced corpus
  (`./run.sh promote --data data/processed/caucafall_enhanced`), which gives exact
  train/serve parity with the default-on enhancer.
* **Caveat to carry forward:** if an operator sets `FALLGUARD_LOW_LIGHT_ENHANCEMENT=false`,
  the promoted checkpoint is then being served out-of-distribution on dark frames. The
  measurement above says the *original* landmarks still work (recall 0.77 / 0.49), but they
  are worse. Turning the enhancer off is a supported configuration, not a free one.

Reports: `reports/lowlight_parity_s06.{json,md}`, `reports/lowlight_parity_s08.{json,md}`.

---

### 5.7 The promoted checkpoint

`./run.sh promote --data data/processed/caucafall_enhanced --architecture lstm --epochs 60`
→ `models/caucafall_lstm_v2.keras` + `.meta.json`.

* Architecture: baseline LSTM (56,453 params) — the 5-fold CV winner.
* Trained on: the enhanced CAUCAFall corpus (1,020 train windows, subjects s02–s05, s08, s09).
* Threshold: **0.90**, selected on the **validation** split only (s06, s10), best F1 0.9158,
  validation recall 0.8503. Recorded in the sidecar as
  `serving.threshold_source = "validation_best_f1"`.
* Test split (s01, s07) scored **once**, after the threshold was fixed: **F1 0.9647, recall
  0.9425, precision 0.9880**.
* Serving:

```dotenv
FALLGUARD_MODEL_PATH=models/caucafall_lstm_v2.keras
FALLGUARD_MODEL_METADATA_PATH=models/caucafall_lstm_v2.meta.json
FALLGUARD_CONFIDENCE_THRESHOLD=0.90
```

The shipped default in `ai/config.py` remains the synthetic checkpoint so a fresh clone runs
without a dataset; promoting is an explicit deployment step.

---

### 5.8 Synthetic pipeline-validation metrics

> **Everything in this subsection was measured on SYNTHETIC rendered data — a fictional
> stick figure produced by `ai/pose/synthetic.py`.** It validates the software pipeline. It
> says **nothing** about fall-detection performance on people. The real benchmark is §5.1.

#### Trained LSTM, held-out synthetic test split

Produced by `python scripts/train.py --synthetic --epochs 150` then
`python scripts/evaluate.py`. Artefacts: `reports/SYNTHETIC_evaluation_*`.

| Metric | Value |
|---|---|
| Accuracy | 0.9459 |
| Precision | 0.7143 |
| Recall | 0.7143 |
| F1 | 0.7143 |
| Samples | 74 windows |
| Positive rate | 0.0946 |
| Confusion matrix | `[[65, 2], [2, 5]]` (rows true, columns predicted) |
| Decision threshold | 0.80 |
| Split | train 179 / val 60 / test 74, 18 groups, group-disjoint |

**Interpretation, stated honestly:** precision 0.71 means roughly 2 of every 7 alerts would
be false. At 74 windows with 7 positives, the confidence interval on that F1 is very wide.
The dominant failure mode is **false negatives** — 2 of 7 falls missed — which is the
dangerous direction for a safety-adjacent tool.

#### Demo run — `scripts/demo.py`

| Measurement | Value |
|---|---|
| Frames processed | 195 |
| Poses detected | 194 (**99.5 %**) |
| Windows scored | 166 |
| Events confirmed | 1 |
| Events stored | 1 |
| Alerts sent / failed | 0 / 1 (dry run — Telegram not configured) |
| Wall time | 25.7 s (7.6 fps, CPU) |
| Peak confidence on the event | 99.9 % |

#### Synthetic generator — per-clip MediaPipe detection

18 clips, 195–260 frames each. Best 100 %, worst 48.1 % (`fall_late`, the slowest descent).
The two low clips are genuinely hard for the detector and their low rate is preserved
honestly rather than filtered out.

#### Mock backend — kinematic heuristic

| Measurement | Value |
|---|---|
| Standing pose | 0.000 |
| Bending over | 0.000 |
| Lying on the floor | 1.000 |
| Empty window | 0.000 |
| Confusion on the synthetic test split | `[[65, 2], [5, 2]]` — accuracy 0.9054, F1 0.3636 |

A heuristic, not a model. It exists so the software is exercisable without a checkpoint,
and it is labelled as such everywhere it appears.

#### Two earlier results, recorded for honesty

| Run | Result | Lesson |
|---|---|---|
| 4 fall recordings, 6 epochs | F1 **0.0000** | Group count, not window count, is the binding constraint on a smoke test |
| 4 fall recordings, 150 epochs | F1 **0.0000** | More epochs cannot fix too few positive windows in the training split |

Both led to generating 18 recordings instead of 7.

---

## 6. Bugs found and fixed during implementation

Recorded because each was a genuine defect caught by a test, not a typo.

| Defect | Impact | Fix |
|---|---|---|
| Rotation normalisation used the **wrong sign** | Amplified camera tilt instead of cancelling it — the model would have been *less* robust to exactly the variation normalisation exists for | Rotate by `−θ`; invariance test added |
| Losing both hips **rejected the whole frame** | A partial detection caused a hard gap | Fall back to the bounding-box diagonal as the scale reference |
| `torso_lean_deg` used the full 2-D norm | Floored at 45° for a perfectly vertical torso, destroying the cue | Use the horizontal component only |
| Kinematic features were computed on the **rotated** pose | `torso_lean_deg` identically zero, hip height sign flipped — the mock backend scored a lying pose at 0.0 | Split into `coordinates` (rotated) and `unaligned` (not rotated) |
| Token redaction regex used `\b` | A token following `bot` in a URL has no word boundary, so **the token was logged in clear text** | Narrow negative lookbehind instead of `\b` |
| `MockFallModel.predict` handled only one window | `scripts/evaluate.py --mock` crashed on a batch | Made it fully Keras-compatible (`(N, 1)`) |
| Pipeline accepted an all-`NaN` landmark array | Reported `pose_detected: true` while producing a gap, corrupting the detection rate | Reject non-finite arrays with a warning |
| `ReduceLROnPlateau` installed without a validation split | Keras warned every epoch and never fired | Install only when a validation split exists |
| Evaluation provenance read from the **path** | `data/processed` contains both real and synthetic data, so synthetic results were labelled "real" | Derive from the data (group ids) instead |
| Dashboard auto-refresh used `sleep()` + `rerun()` | Blocked the script thread every cycle; the app never settled | `st.fragment(run_every=…)` |
| Synthetic demo video used lossy `mp4v` | Compression artefacts cost **55 %** of MediaPipe's detections (99.5 % → 43 %) | Lossless `FFV1` in `.avi` |
| `SYNTHETIC` watermark drawn as a full-width top banner | The horizontal edge suppressed detection — 99.5 % → 53 % | Outlined corner caption instead |
| Fall clips labelled `1` end to end | The pre-fall seconds taught the model to fire on ordinary standing | Per-frame temporal labels; windows labelled by fall-frame share |
| Trainer wrote `evaluation.dataset_kind="real"` for synthetic runs | A synthetic checkpoint's sidecar contradicted itself (`dataset.synthetic == true` but `evaluation.dataset_kind == "real"`), undermining provenance honesty | Derive `dataset_kind` from held-out split `group_id`s via shared `ai.evaluation.evaluate.dataset_kind_from_groups`; regression test added |

The last two are worth emphasising: the demo was made to work by *measuring* detection rate
under each rendering choice, not by guessing. `scripts/generate_sample_data.py
--check-detection` now fails below 80 % so a regression cannot slip back in.

### Phase 3 defects caught by measurement

| Defect | Impact | Fix |
|---|---|---|
| Low-light default threshold was **60** | CAUCAFall's "0 lux" clips measure 69.6/255 (camera auto-gain), so the enhancer touched **0 %** of frames and the feature was silently inert | A/B at 85 measured a real gain; default raised to **85** and documented as measured, not guessed |
| Enhancement changes the feature distribution while serving | A checkpoint trained on original landmarks would be served enhanced frames — a silent train/serve shift | Quantified with `scripts/check_lowlight_parity.py` (s06 +6.15 pp, s08 +14.29 pp recall); the promoted checkpoint is trained on `data/processed/caucafall_enhanced` |
| Augmentation had no leakage guard | Mirroring/jitter applied before the group split could leak a subject into validation | `assert_only_groups` fails the run on any non-training group; a `slow` test asserts the training groups are unchanged |
| UR Fall CSV assumed to have a header | It does not: `sequence, frame, label, +8 sensor floats`, label ∈ {-1, 0, 1} | Parser verified against the real files; ADL sequences forced negative so deliberate lying becomes a hard negative |

---

## 7. How to run

### Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_mediapipe_model.py
cp .env.example .env
```

### Demo (no camera, no dataset, no checkpoint)

```bash
python scripts/generate_sample_data.py
python scripts/demo.py
```

### Full pipeline

```bash
python scripts/train.py --synthetic --epochs 150   # or --data data/processed
python scripts/evaluate.py
uvicorn backend.main:app --host 0.0.0.0 --port 8000
streamlit run frontend/streamlit_app.py
```

### Tests

```bash
pytest                 # 556 passed, 11 deselected
pytest -m slow         # 11 passed
```

### Real-dataset benchmark (CAUCAFall v5)

```bash
./run.sh caucafall-download          # ~136 MB: 100 clips + 20,099 label files
./run.sh caucafall                   # → data/processed/caucafall (~11 MB of landmarks)
python scripts/train.py --data data/processed/caucafall --architecture lstm \
    --epochs 60 --output models/caucafall_lstm.keras
python scripts/train.py --data data/processed/caucafall --architecture bilstm \
    --epochs 60 --output models/caucafall_bilstm.keras
./run.sh tune --model models/caucafall_lstm.keras --data data/processed/caucafall \
    --min-recall 0.90 --output reports/caucafall_threshold_sweep.json
./run.sh caucafall-evaluate --data data/processed/caucafall \
    --model lstm=models/caucafall_lstm.keras \
    --model bilstm=models/caucafall_bilstm.keras \
    --output reports/caucafall_evaluation.json
```

The default serving checkpoint (`models/fallguard_lstm.keras`) is untouched by these
commands; the real models use distinct filenames.

---

## 8. Known limitations

### The model

* **Cross-dataset generalisation is the largest gap.** Zero-shot on UR Fall: F1 **0.27–0.30**
  against 0.88 in-domain, ROC-AUC 0.61–0.64 (§5.4). Precision is the casualty because UR
  Fall's ADL set includes deliberate lying. No domain adaptation has been attempted.
* **Dark subjects are still the weakest in-domain case.** Low-light enhancement fixed the
  *input* (pose detection 60.25 % → 73.38 % on dark fall clips, §5.2). With the enhanced
  corpus the 5-fold CV improves overall (baseline LSTM F1 0.8832 → **0.8990**, recall
  0.8583 → 0.8854) and fold 2 rises 0.7086 → **0.7391** (s08 recall 0.4921 → 0.6190,
  s06 recall 0.7692 → 0.9846). It is narrowed, not closed: fold 2 is still the worst fold
  and its recall is still ~0.60.
* **The single-split benchmark rests on two subjects.** F1 0.9474 / 0.9711 was measured on
  `caucafall_s01` and `caucafall_s07` only, both well lit. Quote the 5-fold
  **0.8832 ± 0.0967** instead (§5.3).
* **Fallen state, not falling.** CAUCAFall labels "person is on the ground", so no lead-time
  or time-to-alert claim can be made from these metrics.
* Binary `FALL` / `NORMAL`. No severity, no recovery, no near-miss class.
* The BiLSTM cannot stream, so it adds window latency and is not the serving default.
* Normalisation assumes a visible torso. Busy backgrounds, loose clothing and heavy
  occlusion degrade detection. Partial occlusion is flagged but not reconstructed.
* The shipped default serving checkpoint is the **synthetic** one so a fresh clone runs; the
  promoted real checkpoint (`models/caucafall_lstm_v2.keras`, §5.7) must be selected
  explicitly via `FALLGUARD_MODEL_PATH`.

### The system

* **Not a medical device.** No injury assessment, no triage, no clinical decision support.
* Alerts depend solely on Telegram. No SMS, e-mail or local siren fallback.
* Single camera, single process. `--workers > 1` is wrong: each worker would open the
  camera and hold a partial window.
* **API authentication is opt-in.** Set `FALLGUARD_API_KEY` to require `X-API-Key` on
  every endpoint except `/health`, `/`, `/docs*` and `OPTIONS` (constant-time compare,
  redacted from logs). With the variable empty the API is unauthenticated — do not expose
  it to an untrusted network.
* CORS defaults to `allow_origins: ["*"]`. Set `FALLGUARD_CORS_ORIGINS` (JSON list or
  comma-separated) to narrow it in production.
* Event store is a single SQLite file (schema v2, WAL) — fine for one camera, not a
  distributed store.
* Retention is a row count (`max_events=5000`), not a time window.
* Status changes are audited: `updated_at` plus `event_audit_log`, exposed at
  `GET /events/{id}/audit`. The audit trail is per-event only (no bulk export).
* CPU throughput is roughly 8–30 fps at 640×480, bounded by MediaPipe.
* English-language alert formatting only.

---

## 9. Next steps

Ordered by value. Phase 1 (2026-11-29) delivered the tooling, Phase 2 the first real
benchmark, Phase 3 the low-light work, the 5-fold CV, the UR Fall external test and the
production hardening. What remains is closing the gaps those phases exposed.

### 1. Close the domain gap (UR Fall F1 0.27–0.30) — **the biggest weakness now**

* The zero-shot result (§5.4) is the honest headline: a model that scores 0.88 in-domain
  scores 0.27–0.30 on UR Fall, mostly because UR Fall's ADL set contains deliberate lying
  which the CAUCAFall-trained model reads as a fallen state.
* Options, in increasing order of effort: (a) accept it and scope the deployment claim to
  the CAUCAFall-like camera and lighting; (b) add a "person has been still for N seconds"
  second signal to suppress the deliberate-lying false alarms; (c) domain adaptation on
  unlabelled target frames; (d) multi-dataset training with a genuinely untouched external
  split kept for reporting.
* Whatever is chosen, **do not tune on UR Fall** — it is the only external evidence we have.

### 2. Recover dark-subject recall *in the model* — partly done

* Low-light enhancement fixed the *input*: dark fall-clip pose detection 60.25 % → 73.38 %
  (§5.2), and it is now on by default.
* Retraining on the enhanced corpus moved the *model* too: baseline 5-fold F1 0.8832 →
  **0.8990**, fold 2 F1 0.7086 → 0.7391, s08 recall 0.4921 → 0.6190 (§5.3). The gap is
  narrowed, not closed — fold 2 remains the worst fold.
* Because serving now enhances, the promoted checkpoint has been retrained on
  `data/processed/caucafall_enhanced` for exact train/serve parity (§5.6, §5.7). What remains
  is closing the residual dark-subject gap itself — an IR/near-IR pose model, or more dark
  training data — not the parity plumbing.

### 3. Pick a production operating point

* `./run.sh promote` trains the final checkpoint and writes the validation-selected threshold
  into `.meta.json` (`serving.confidence_threshold`). The *policy* choice — how much recall to
  trade for false alarms — still belongs to the operator.

### 4. Promote a real checkpoint to the serving path

* The shipped default `models/fallguard_lstm.keras` is still the synthetic model so a fresh
  clone runs. Point `FALLGUARD_MODEL_PATH` / `FALLGUARD_MODEL_METADATA_PATH` at the promoted
  `models/caucafall_lstm_v2.keras` and set the printed threshold.

### 5. Live Telegram + camera validation

* Configure `.env` with `FALLGUARD_TELEGRAM_BOT_TOKEN`, `FALLGUARD_TELEGRAM_CHAT_ID`,
  `FALLGUARD_TELEGRAM_DRY_RUN=false`.
* Verify delivery: `python scripts/test_telegram.py --send`.
* Run the monitor/API on a webcam and confirm end-to-end alert latency and false-alarm rate.
* A real-clip CPU benchmark exists (`reports/benchmark_real_cpu.json`, §5.5); a live-camera
  soak test does not.

### 6. Close the remaining production gaps

* **Done:** `FALLGUARD_API_KEY` (opt-in X-API-Key auth), `FALLGUARD_CORS_ORIGINS`,
  `updated_at` + `event_audit_log` with `GET /events/{id}/audit` (schema v2, in-place
  migration), API-key log redaction.
* **Still open:** time-based retention (currently row-count only), and a second alerting
  channel (SMS, e-mail, local siren) — Telegram remains a single point of failure.

---

## 10. Acceptance criteria

| Criterion | Status |
|---|---|
| Requirements read and understood | ✅ specification used; assumptions A1–A14 recorded; Vietnamese source kept at `docs/prd-source-vi.md` |
| `IMPLEMENTATION_PLAN.md` exists | ✅ |
| MediaPipe Pose works | ✅ real landmarker, verified on real frames |
| 33 landmarks extracted | ✅ asserted in tests |
| Preprocessing works | ✅ 32 tests, invariances verified |
| Sequence pipeline works | ✅ gaps preserved, density gated |
| LSTM/BiLSTM interface works | ✅ both build, train, save, reload |
| Model inference works with a checkpoint | ✅ round trip verified; contract validation active |
| Evaluation pipeline works | ✅ 3 artefacts; refuses to fabricate |
| **Real-dataset benchmark exists** | ✅ CAUCAFall v5, 100 clips / 10 subjects / 19,877 frames, group-disjoint split, per-subject tables |
| **No fabricated metrics** | ✅ every number traced to `reports/*.json`; dark-subject failure reported alongside the aggregate |
| FastAPI runs | ✅ verified with a live server |
| Event manager works | ✅ confirmed → persisted → alerted |
| Telegram works or has a mock fallback | ✅ dry-run fallback verified; live send untested (no token) |
| Streamlit dashboard runs | ✅ verified against a live backend and offline |
| Event history works | ✅ list, filter, detail, acknowledge, paginate |
| Privacy requirements met | ✅ no raw video stored, no identity recognition, skeleton-first UI |
| Unit tests exist | ✅ 471 unit tests (470 fast + 1 slow) |
| Integration tests exist | ✅ 94 integration tests (84 fast + 10 slow), plus API/dashboard coverage |
| `pytest` succeeds | ✅ 556 passed fast, 11 slow passed |
| README complete | ✅ 16 sections |
| `.env.example` exists | ✅ |
| No hard-coded credentials | ✅ asserted by tests; `.env` git-ignored |
| No fabricated AI results | ✅ synthetic results labelled and prefixed `SYNTHETIC_`; real results unprefixed and provenance-tagged |
