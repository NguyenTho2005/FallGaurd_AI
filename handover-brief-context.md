# Handover Brief — FallGuard AI Phase 1 (hardening) + Phase 2 (real CAUCAFall benchmark)

**Date:** 2026-11-29
**Scope executed:** Phase 1 (P0 bug fixes/hygiene + P0/P1 tooling and live-camera hardening) **and Phase 2** (download, ingest, train and evaluate on the real CAUCAFall v5 corpus). Every Phase 2 number below was measured; nothing was estimated.

## 1) What changed

### P0 — Bug fixes & hygiene
- **Fixed synthetic provenance bug in training metadata** (`ai/training/trainer.py`, `ai/evaluation/evaluate.py`):
  - Added shared provenance helpers: `is_synthetic_group`, `is_synthetic_groups`, `dataset_kind_from_groups` in `ai/evaluation/evaluate.py`.
  - `_evaluate_split` now derives `evaluation.dataset_kind` from held-out split `group_id`s (not default `"real"`).
  - Added regression test `test_synthetic_training_metadata_reports_synthetic_provenance` in `tests/integration/test_training_smoke.py` asserting `dataset.synthetic == True` **and** `evaluation.dataset_kind == "synthetic"`.
- **Pinned `requests` explicitly** in `requirements.txt` (`requests>=2.31,<3`) because `frontend/streamlit_app.py` imports it directly; dashboard tests still mock `requests` (no httpx migration).
- **Populated `PRD.md`** with a structured engineering PRD synthesized from `IMPLEMENTATION_PLAN.md`, `IMPLEMENTATION_STATUS.md`, and `docs/`. Preserved the canonical non-medical-device disclaimer.
- **Preserved original Vietnamese PRD content** by moving it to `docs/prd-source-vi.md` (git mv), because the old PRD was not empty; the new English `PRD.md` is the authoritative engineering PRD and references the preserved source.

### P0 — Real-dataset pipeline & evaluation tooling
- **`scripts/extract_landmarks.py`** (new): production CLI to convert videos into `.npy` + JSON sidecars consumed by `scripts/train.py --data` and `scripts/evaluate.py`.
  - Supports CSV/JSON manifest (`video_path,label,group_id,fall_start_frame,fall_end_frame`) and folder discovery.
  - Preserves `group_id` for group-disjoint splitting; supports temporal fall spans via `frame_labels`.
  - Keeps missing poses as zero landmark frames (visibility 0) to preserve timeline alignment; **never writes raw video frames/images**.
  - Uses stub/injected estimator in tests (no network/GPU).
- **`ai/training/dataset.py`**: added `VideoSpec`, `build_frame_labels`, `extract_samples_from_specs`; kept backward-compatible `extract_samples_from_videos` wrapper.
- **`scripts/tune_threshold.py`** (new): sweeps thresholds 0.10–0.95 (step 0.05) on **validation split only**; reports Precision/Recall/F1/FPR/FNR/confusion matrix; highlights best-F1 and best-precision meeting `--min-recall`; refuses empty/single-class validation; marks SYNTHETIC output.
- **`scripts/compare_models.py`** (new): trains/evaluates LSTM vs BiLSTM on same deterministic group-disjoint split; reports params, inference latency, test metrics; writes JSON + Markdown to `reports/` (SYNTHETIC_ prefix when synthetic); refuses empty/single-class test split.

### P1 — Live camera hardening, benchmark, Telegram check
- **Bounded drop-oldest monitor queue** (`backend/services/inference_service.py`, `ai/config.py`, `backend/api/schemas.py`):
  - Added `FALLGUARD_MONITOR_QUEUE_SIZE` (default 2, 1–64).
  - `CameraMonitor` now decouples capture/inference with a bounded queue that drops the **oldest queued frame** when full; tracks `dropped_frames` and `queue_depth`.
  - `/status` pipeline payload additively exposes `monitor_queue_size`, `monitor_queue_depth`, `monitor_dropped_frames` (schema defaults preserve compatibility).
  - `FALLGUARD_ENABLE_MONITOR` remains default `false`; RLock/shutdown behavior preserved.
- **`scripts/benchmark.py`** (new): measures FPS and mean/p50/p95/p99 latency per stage (pose, preprocess, inference, total) on video or synthetic frames; supports `--backend mock|keras`; tags backend/data kind and env; writes JSON with `--output`.
- **`scripts/test_telegram.py`** (new): builds `[TEST]` alert via `TelegramAlertSender`/`formatter.py`; dry-run by default; real send requires `--send` and configured env; redacts secrets in diagnostics; no real network in unit tests.

### Docs / ops
- Updated `run.sh` with commands: `extract`, `tune`, `compare`, `benchmark`, `test-telegram`.
- Updated `README.md` PRD note, `IMPLEMENTATION_PLAN.md` source note, `IMPLEMENTATION_STATUS.md`, `PROJECT_CONTEXT.md`.
- Small correctness fix: `scripts/evaluate.py` and `scripts/tune_threshold.py` set `model_metadata_path` to the selected checkpoint sidecar when present.

## 2) Files added / modified

### Added
- `scripts/extract_landmarks.py`
- `scripts/tune_threshold.py`
- `scripts/compare_models.py`
- `scripts/benchmark.py`
- `scripts/test_telegram.py`
- `tests/unit/test_phase1_scripts.py`
- `docs/prd-source-vi.md` (moved from `PRD.md`)
- `handover-brief-context.md`
- `scripts/download_caucafall.py` (Phase 2)
- `scripts/prepare_caucafall.py` (Phase 2)
- `scripts/evaluate_caucafall.py` (Phase 2)
- `tests/unit/test_download_caucafall.py`, `tests/unit/test_prepare_caucafall.py`, `tests/unit/test_evaluate_caucafall.py` (Phase 2)
- `docs/DATASET_PIPELINE.md` (Phase 2)
- `Use.md`, `PROJECT_CONTEXT.md` (Phase 1/2 context)

### Modified
- `ai/config.py` (added `monitor_queue_size`)
- `ai/evaluation/evaluate.py` (shared provenance helpers)
- `ai/training/dataset.py` (VideoSpec/manifest extraction helpers)
- `ai/training/trainer.py` (dataset_kind from group provenance)
- `backend/api/schemas.py` (additive monitor queue fields in `PipelineStatus`)
- `backend/services/inference_service.py` (bounded drop-oldest CameraMonitor + status exposure)
- `scripts/evaluate.py` (use shared provenance + sidecar path fix)
- `scripts/train.py` (accept `argv` for CLI testability)
- `tests/integration/test_training_smoke.py` (synthetic provenance regression test)
- `tests/integration/test_service.py` (monitor stop assertion made robust for fast self-stop)
- `tests/unit/test_evaluation.py` (provenance helper test)
- `requirements.txt` (explicit `requests` pin)
- `run.sh` (new commands: `extract`, `tune`, `compare`, `benchmark`, `test-telegram`, plus `caucafall-download`, `caucafall`, `caucafall-evaluate`)
- `README.md`, `PRD.md`, `IMPLEMENTATION_PLAN.md`, `IMPLEMENTATION_STATUS.md`, `PROJECT_CONTEXT.md`, `Use.md`, `handover-brief-context.md`

## 3) Verification evidence

Executed in `/media/tho/NEW DATA1/FallGuard_AI` with `.venv/bin/python` (Python 3.12.3):

- `python -m compileall ai backend frontend scripts tests` → **pass** (exit 0).
- `pytest -q` (default addopts, excludes slow) → **554 passed, 11 deselected** (Phase 3 final).
- `pytest -m slow -q` → **11 passed, 554 deselected**.
- Smoke checks:
  - `scripts/extract_landmarks.py --help` → OK
  - `scripts/tune_threshold.py --help` → OK
  - `scripts/compare_models.py --help` → OK
  - `scripts/benchmark.py --source synthetic --frames 5 --backend mock --output /tmp/fg_bench.json` → OK (JSON report written)
  - `scripts/test_telegram.py` (no args) → OK (dry-run, no network)
  - `scripts/tune_threshold.py --synthetic --model models/fallguard_lstm.keras` → OK (validation split only, SYNTHETIC report)
  - `scripts/download_caucafall.py --limit-clips 2` → OK (303 files, tree reconstructed)
  - `scripts/prepare_caucafall.py --dry-run` → OK (all 100 clips parsed, 0 failures)
  - `scripts/evaluate_caucafall.py --help` → OK

## 4) Invariants check (explicit)

- One-way dependency preserved: `backend → ai`; no backend/HTTP/Telegram/SQLite imports inside `ai/`.
- New tunables only in `ai/config.py` (`monitor_queue_size`, `FALLGUARD_MONITOR_QUEUE_SIZE`).
- Serving contract unchanged: `FEATURE_SPEC_VERSION` still `1.0.0`, 145-D layout unchanged.
- Privacy preserved: no raw video frames/images written; extraction writes only `.npy` landmarks + JSON metadata; `FALLGUARD_STORE_RAW_VIDEO` remains false.
- Evaluation honesty preserved: empty/single-class splits refuse/fail; SYNTHETIC provenance derived from `group_id`s; no fabricated metrics.
- Disclaimer preserved in `PRD.md` and existing user-facing outputs.
- Secrets safety preserved: no token/chat id hardcoded or printed; Telegram test CLI redacts diagnostics.
- Phase 2 additions kept every one of the above: `group_id` is the bare subject id (`caucafall_s01`…`s10`) so provenance reads `real` and no person crosses splits; label mapping is read from the dataset's own `classes.txt` rather than hardcoded; raw `.avi`/`.png` stay under the git-ignored `data/raw/`, and only `.npy` landmarks + JSON are written to `data/processed/`.

## 5) Phase 2 — real CAUCAFall v5 benchmark (executed 2026-11-29)

**Dataset:** CAUCAFall v5, DOI `10.17632/7w7fccy7ky.5`, **CC BY 4.0**. Schema, label-mapping
proof, frame-alignment proof and full result tables live in
[`docs/DATASET_PIPELINE.md`](docs/DATASET_PIPELINE.md) — that document is authoritative.

### What was added in Phase 2

- **`scripts/download_caucafall.py`**: Mendeley publishes the dataset as **40,209 individual
  files**, not archives (no bulk-zip endpoint exists). The script reads the public API,
  reconstructs `Subject N/<Activity>/` from each folder's `.avi` name, and downloads only
  `.avi` + `.txt` (**135.8 MB instead of 8.32 GB** — the 8.2 GB of `.png` frames are
  pre-extracted duplicates). Resumable `Range`, retries/backoff, size verification, manifest.
- **`scripts/prepare_caucafall.py`**: builds the per-frame label timeline from the dataset's
  own `classes.txt` + YOLO files (nothing inferred from the activity name), handles the three
  filename schemes found in v5, aligns `frame i → ordinal i+1` (proven against the PNG
  frames), keeps pose dropouts as zero rows, and writes `.npy` + sidecar + `manifest.csv` +
  `ingestion_summary.json`. `group_id` is the **subject only** (`caucafall_s01`…`s10`), so
  the split can never leak a person and provenance reads `real`.
- **`scripts/evaluate_caucafall.py`**: per-subject held-out report with a leakage re-check,
  three operating points chosen on **validation only**, per-subject × class tables, and a
  Markdown comparison of LSTM vs BiLSTM.
- Tests: `test_download_caucafall.py` (22), `test_prepare_caucafall.py` (39),
  `test_evaluate_caucafall.py` (12) — all fixture-based, no download needed.
- `run.sh`: `caucafall-download`, `caucafall`, `caucafall-evaluate`.

### Verified schema facts (empirical, not assumed)

| Fact | Evidence |
|---|---|
| `classes.txt` = `nofall`+`fall` on all 50 fall clips; `nofall` only on all 50 ADL clips | counted across all 100 clips |
| Class `0` = no fall, class `1` = fall | no ADL clip has a single class-1 frame; every fall clip transitions `0 → 1` exactly once and never returns |
| Label file = `<class_id> <cx> <cy> <w> <h>` | parsed on every file; any deviation raises |
| Label ordinal `N` ↔ decoded frame `N−1` | PNG-vs-AVI mean abs diff 2.62 @ N−1 vs 3.61 @ N (and 2.68 vs 2.92), minimum over a ±6-frame search |
| Dataset labels "person is on the ground", not "falling" | box centre `cy` goes 0.23 → 0.75 and class 1 starts at `cy ≈ 0.67` |

### Ingestion result

| Metric | Value |
|---|---:|
| Clips / subjects | 100 / 10 |
| Decoded frames | 19,877 |
| Fall frames | 6,317 (31.8 %) |
| Pose detection | 85.5 % (16,995 frames) |
| Skipped / failed | 0 / 0 |
| Output | ~11 MB of `.npy` + `.json` |

### Training and held-out evaluation

Split is **group-disjoint by subject**: train s02/s03/s04/s05/s08/s09 (1,020 windows),
val s06/s10 (413), test s01/s07 (310). Window 30 frames, stride 10, 145-D features
unchanged, threshold 0.80.

| Model | Params | Accuracy | Precision | Recall | F1 | Specificity | CM |
|---|---:|---:|---:|---:|---:|---:|---|
| LSTM | 56,453 | 0.9710 | 0.9643 | 0.9310 | 0.9474 | 0.9865 | `[[220,3],[6,81]]` |
| BiLSTM | 112,261 | **0.9839** | **0.9767** | **0.9655** | **0.9711** | 0.9910 | `[[221,2],[3,84]]` |

### ⚠ The finding to carry forward

The test split holds the two **best-lit** subjects. The **0-lux** validation subject
`caucafall_s06` scores recall **0.5538 (LSTM) / 0.4615 (BiLSTM)** with precision ≥ 0.94 —
**roughly half the falls are missed in darkness**, and pose detection itself drops to 74.5 %
there (57.0 % on the other 0-lux subject). Quoting the aggregate F1 alone would be
misleading. A second honest note: the validation-optimal threshold (0.60) scores *worse* on
test than the default 0.80, because validation is dominated by the dark subject.

### Exact commands used

```bash
cd "/media/tho/NEW DATA1/FallGuard_AI"
source .venv/bin/activate

# 1) Download (135.8 MB; resumable — 51 transient SSL/size failures cleared on a rerun)
python scripts/download_caucafall.py --workers 24 --dest data/raw/caucafall/extracted
python scripts/download_caucafall.py --check-only          # verify every file by size

# 2) Ingest (~25 min on CPU; 19,877 frames through MediaPipe)
python scripts/prepare_caucafall.py --overwrite

# 3) Train both architectures
python scripts/train.py --data data/processed/caucafall --architecture lstm   --epochs 60 \
  --output models/caucafall_lstm.keras --quiet
python scripts/train.py --data data/processed/caucafall --architecture bilstm --epochs 60 \
  --output models/caucafall_bilstm.keras --quiet

# 4) Validation-only threshold sweep + per-subject held-out report
python scripts/tune_threshold.py --model models/caucafall_lstm.keras \
  --data data/processed/caucafall --min-recall 0.90 \
  --output reports/caucafall_threshold_sweep.json
python scripts/evaluate_caucafall.py --data data/processed/caucafall \
  --model lstm=models/caucafall_lstm.keras \
  --model bilstm=models/caucafall_bilstm.keras \
  --output reports/caucafall_evaluation.json

# 5) Plain held-out metrics for the real LSTM (writes unprefixed evaluation_*)
python scripts/evaluate.py --model models/caucafall_lstm.keras --data data/processed/caucafall
```

### Artefacts

```
docs/DATASET_PIPELINE.md                      schema + alignment proofs + all result tables
reports/caucafall_evaluation.json             sweeps, operating points, per-subject rows
reports/caucafall_evaluation.md               rendered tables
reports/caucafall_threshold_sweep.json        LSTM validation-only sweep
reports/evaluation_{metrics.json,classification_report.txt,confusion_matrix.png}   real, unprefixed
models/caucafall_lstm.keras  + .meta.json     dataset.synthetic=false, evaluation.dataset_kind="real"
models/caucafall_bilstm.keras + .meta.json
data/processed/caucafall/{manifest.csv,ingestion_summary.json}
```

The synthetic smoke artefacts remain separately prefixed `SYNTHETIC_*`. The default serving
checkpoint `models/fallguard_lstm.keras` was **not** overwritten.

### Optional disk cleanup (never automatic)

```bash
# Only relevant if you downloaded with --include-frames (adds 8.2 GB of .png)
find data/raw/caucafall/extracted -name '*.png' | wc -l    # inspect first
find data/raw/caucafall/extracted -name '*.png' -delete    # then delete
```

Keep the `.avi` + `.txt` files: landmarks cannot be regenerated from `.npy` alone, so a
different stride or pose model needs the originals.

## 6) Remaining gaps (after Phase 2)

- **Night-time recall is the open safety issue:** 0.46–0.55 recall on the 0-lux subject at
  precision ≥ 0.94, because pose detection itself falls to 57–75 % without light. Needs IR
  capture or a low-light-trained pose model — not a threshold change.
- **Benchmark breadth:** the held-out test split is 2 subjects, both well lit. A second
  dataset or repeated leave-subjects-out folds are needed before generalising.
- **No production operating point chosen:** the sweep exists; the false-alarm vs missed-fall
  cost ratio has to come from the operator.
- **Default serving checkpoint is still synthetic** (`models/fallguard_lstm.keras`); the real
  models are separate files and must be promoted via `FALLGUARD_MODEL_PATH`.
- No real Telegram delivery confirmation in this environment (no credentials).
- No real webcam load/performance validation in this environment.
- API auth/CORS hardening, retention time policy, ack audit trail, and second alert channel
  remain roadmap items.

---

## 7) Phase 3 — low-light, augmentation, 5-fold CV, UR Fall external test (executed 2026-11-29)

Phase 3 asked four questions and answered each with a measurement rather than an opinion.
Nothing below is estimated; every number is reproducible with the command shown.

### 7.1 Low-light enhancement — measured, then enabled by default

Added `ai/pose/low_light.py` (LAB-CLAHE + adaptive gamma) and wired it **inside**
`PoseEstimator.process`, before MediaPipe, so ingestion and serving share one code path.

`scripts/ab_low_light.py` feeds each decoded frame to two independent estimators (OFF and ON)
and reports pose-detection rate, luminance, enhanced-frame share and latency.

**The first surprise:** CAUCAFall's "0 lux" clips measure **69.6/255** mean luminance, not 0 —
the camera's auto-gain lifts them. At the original threshold of 60 the enhancer touched
**0 %** of frames, so the A/B was a no-op (66.54 % vs 66.54 %). That run is kept as evidence in
`reports/lowlight_ab.md`.

**At threshold 85**, which actually engages:

| group | clips | frames | OFF pose rate | ON pose rate | delta |
|---|---:|---:|---:|---:|---:|
| s06+s08 (0 lux), fall activities | 10 | 2,141 | 0.6025 | **0.7338** | **+13.12 pp** |
| s06+s08 (0 lux), non-fall | 10 | 2,124 | 0.7288 | 0.7505 | +2.17 pp |
| s05+s09 (127–128 lux) | 20 | 4,328 | 0.9032 | 0.9016 | −0.16 pp |
| s01 (210 lux control) | 10 | 1,644 | 0.9142 | 0.9142 | 0.00 pp |

Latency: the ON estimator is always measured second, so its raw delta carries an ~8 ms
ordering bias (measured on the well-lit control, where 0 % of frames were enhanced). Net
**≈3.5 ms/frame**.

**Decision:** `FALLGUARD_LOW_LIGHT_ENHANCEMENT=true`, `FALLGUARD_LOW_LIGHT_THRESHOLD=85` is now
the default in `ai/config.py` and `.env.example`. Reports: `reports/lowlight_ab_t85.md`,
`reports/lowlight_ab_midlight.md`.

### 7.2 Skeleton augmentation — implemented, measured, left off

`ai/training/augmentation.py` adds anatomically valid mirroring (x → 1−x **and** a left/right
MediaPipe index swap), Gaussian jitter, simulated detector dropout and 0.85–1.15× temporal
rescaling. It operates on raw `(T, 33, 4)` landmarks **after** the group-disjoint split and
**only** on the training groups; `assert_only_groups` fails the run on any leakage, and the
metadata sidecar records `train_groups`, `train_windows_before/after`.

`--augment` / `FALLGUARD_AUGMENT_TRAINING=true` enables it. **Default stays off**, because the
5-fold CV (§7.3) shows no aggregate gain.

### 7.3 Five-fold Leave-2-Subjects-Out CV

`ai/training/cv.py` builds deterministic folds (pure function, unit-tested); `scripts/cv_caucafall.py`
runs them and optionally saves per-fold checkpoints.

Fold assignment (seed `20240917`): fold0 test s10/s07 val s06/s04 · fold1 test s06/s04 val s08/s03 ·
fold2 test s08/s03 val s02/s09 · fold3 test s02/s09 val s05/s01 · fold4 test s05/s01 val s10/s07.
Every subject is held out exactly once; 6 train / 2 val / 2 test; threshold = best F1 on the
fold's validation split, applied unchanged to test; 40 epochs; 934 s for all 15 fits.

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.9324 ± 0.0483 | 0.9346 ± 0.0541 | 0.8583 ± 0.1602 | **0.8832 ± 0.0967** | 0.9667 ± 0.0296 | 0.9730 ± 0.0228 | 0.9337 ± 0.0489 |
| + augmentation, LSTM | 0.9287 ± 0.0448 | 0.9313 ± 0.0479 | 0.8507 ± 0.1673 | 0.8755 ± 0.0980 | 0.9639 ± 0.0292 | 0.9732 ± 0.0242 | 0.9355 ± 0.0505 |
| + augmentation, BiLSTM | 0.9234 ± 0.0464 | 0.9148 ± 0.0698 | 0.8619 ± 0.1717 | 0.8718 ± 0.0960 | 0.9501 ± 0.0508 | 0.9752 ± 0.0240 | 0.9447 ± 0.0481 |

Honest reading: fold 2 (test s08+s03, both dark-ish) is hard for every model — F1 ≈ 0.69–0.71,
recall ≈ 0.52–0.55, precision 1.00. Augmentation differences (≈0.008 F1) are far inside the
±0.096 fold spread, so the honest conclusion is **no measurable gain**. ROC-AUC is stable
(0.973–0.975) while F1 varies, which is threshold sensitivity, not a ranking failure.

### 7.4 UR Fall — a genuine zero-shot external test

`scripts/download_urfall.py` (resumable, verifies `Content-Length`) fetched **72/72** files
(70 camera-0 clips + 2 CSVs, 0 failures). `scripts/prepare_urfall.py` ingested **70/70**
sequences (30 fall / 40 ADL), 11,936 frames, 1,803 positive (15.1 %), 69.4 % pose detection,
0 skipped. `group_id` = `urfall_fall_01`…`urfall_adl_40` — distinct and never synthetic.

**Verified schema (inspected, not assumed):** headerless rows
`sequence, frame, label, +8 sensor floats`, with `label ∈ {-1, 0, 1}` = not-lying / falling /
lying. ADL sequences contain `0`/`1` frames because some activities are deliberate lying down;
those are forced **negative** (hard negatives) in the binary policy.

Binary policy: a fall-sequence frame is positive when the raw label is in `{0, 1}`
(falling + lying), matching CAUCAFall's fallen-state annotation. A `lying_only` sensitivity
policy is reported from the same `raw_frame_labels`, with no re-extraction.

`scripts/evaluate_cross_dataset.py` applies each fold checkpoint's **own validation threshold**
unchanged. **UR Fall was never trained on and never used to tune a threshold.**

Primary policy (`falling + lying`), mean ± std over the 5 checkpoints:

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC | fall seqs | ADL false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.7677 ± 0.1056 | 0.3352 | 0.2887 | 0.2687 ± 0.0525 | 0.8434 | 0.6133 ± 0.0417 | 0.2839 | 13/30 | 19/40 |
| + aug, LSTM | 0.7716 ± 0.1080 | 0.3477 | 0.2915 | 0.2830 ± 0.0666 | 0.8474 | 0.6336 ± 0.0198 | 0.3331 | 14/30 | 19/40 |
| + aug, BiLSTM | 0.7581 ± 0.1229 | 0.3467 | 0.3465 | 0.3018 ± 0.0478 | 0.8231 | 0.6370 ± 0.0409 | 0.3314 | 16/30 | 21/40 |

**This is the headline honesty result:** in-domain F1 ≈ 0.88 collapses to 0.27–0.30 out of
domain. Precision is the casualty (0.93 → 0.34) because UR Fall's ADL set contains deliberate
lying, which the CAUCAFall-trained model reads as a fallen state. Under the `lying_only`
policy F1 rises to 0.326–0.360 and ROC-AUC to 0.81–0.85, which says the *ranking* transfers
better than the *operating point* does. Report:
`reports/urfall_external_evaluation.{json,md}`.

### 7.5 Production hardening

- **`FALLGUARD_API_KEY`** (opt-in; empty = off so dev/test still work): constant-time compare,
  `X-API-Key` header, `/health`, `/` and docs stay public, `OPTIONS` exempt so CORS preflight
  works, rejections logged, key redacted from logs.
- **`FALLGUARD_CORS_ORIGINS`**: JSON list or comma-separated; default `["*"]` for the local
  Streamlit dashboard.
- **Audit trail**: schema v2 adds `updated_at` plus an `event_audit_log` table; v1 databases
  migrate in place (backfilled from `created_at`, idempotent on reopen). New
  `GET /events/{event_id}/audit`. `PATCH` now records `old_status → new_status`, note and
  timestamp. Cascade delete keeps the log consistent.
- **`scripts/promote_model.py`**: trains the final checkpoint on the group-disjoint split,
  selects the threshold on validation only, writes it into `.meta.json` under
  `serving.confidence_threshold`, and prints the two `.env` lines to set.

### 7.6 New commands

```bash
./run.sh caucafall-cv --save-models models/cv_caucafall   # 5-fold L2SO CV + checkpoints
./run.sh lowlight-ab                                      # OFF vs ON pose detection
./run.sh lowlight-parity                                  # original vs enhanced landmarks, same checkpoint
./run.sh urfall-download                                  # 72 files, resumable
./run.sh urfall                                           # ingest 70 sequences → landmarks
./run.sh cross-dataset                                    # zero-shot CAUCAFall → UR Fall
./run.sh promote --architecture lstm --epochs 60          # final checkpoint + threshold
```

### 7.7 Test suite

New unit suites: `test_low_light.py`, `test_augmentation.py`, `test_cv.py`, `test_urfall.py`,
`test_repository_audit.py`, `test_cross_dataset.py`, `test_promote_model.py`,
`test_lowlight_ab.py`, `test_lowlight_parity.py`; integration: `test_api_hardening.py`; a
`slow`-marked augmentation-leakage test in `test_training_smoke.py`; API-key redaction tests in
`test_frontend_and_logging.py`. `compileall` is clean.

### 7.8 What is still open after Phase 3

- **Domain shift is now the top risk** (UR Fall F1 0.27–0.30). It needs domain adaptation or
  multi-dataset training, not tuning.
- **Train/serve parity for the enhancer** — serving now enhances by default, so the promoted
  checkpoint should be trained on `data/processed/caucafall_enhanced`.
  `./run.sh lowlight-parity` quantifies how much this matters for the 0-lux subject.
- Telegram live delivery, real-camera soak testing, time-based retention and a second alert
  channel remain open.