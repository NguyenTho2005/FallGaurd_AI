# Dataset pipeline — CAUCAFall v5 → FallGuard AI landmarks

This document records **what the CAUCAFall v5 files actually contain**, how the ingestion
script turns them into FallGuard AI training samples, and the numbers the resulting dataset
produced. Everything below was verified against the downloaded files on 2026-11-29; nothing
here is assumed from the paper.

- Dataset: **CAUCAFall** (`Dataset CAUCAFall`)
- Version: **5** (published 2025-03-18)
- DOI: `10.17632/7w7fccy7ky.5`
- Licence: **CC BY 4.0** — attribution required, modifications must be indicated
- Publisher: Mendeley Data

> **Attribution.** If you publish results produced with this pipeline, cite the dataset:
> Ramón A. A. et al., *CAUCAFall: A dataset for human fall detection*, Mendeley Data, v5,
> doi:10.17632/7w7fccy7ky.5, CC BY 4.0. This project stores **derived pose landmarks**, not
> the original media.

---

## 1. Why downloading needs a script

Mendeley publishes CAUCAFall v5 as **40 209 individual files**, not as archives. There is no
bulk-zip endpoint (`/archive`, `/zip`, `/download` and `5.zip` all 404/redirect-loop). The
public API returns a flat file list keyed by `folder_id`, with the directory structure only
implied by the file names.

Payload breakdown (from the API's own `size` fields):

| Extension | Files | Size |
|---|---:|---:|
| `.png` | 20 001 | 8 182 MB |
| `.avi` | 100 | 135 MB |
| `.txt` | 20 099 | 0.8 MB |
| `.jpeg` (figures) | 8 | 1.1 MB |
| `.xlsx` (details) | 1 | 0.01 MB |
| **Total** | **40 209** | **8.32 GB** |

The 8.2 GB of `.png` files are frames **pre-extracted from the `.avi` clips**. FallGuard
extracts poses from the clips directly, so the PNGs are redundant for this project.
`scripts/download_caucafall.py` therefore defaults to `.avi` + `.txt` only — **136 MB instead
of 8.3 GB** — and offers `--include-frames` if you ever want the images.

```bash
# ~136 MB: clips + per-frame labels
./run.sh caucafall-download

# everything, including the 8.2 GB of PNG frames
./run.sh caucafall-download --include-frames
```

The downloader resumes partial files with HTTP `Range`, retries transient errors with
backoff, verifies each file against the size the API reported, and writes
`data/raw/caucafall/extracted/download_manifest.json`.

---

## 2. Verified on-disk layout

```
data/raw/caucafall/extracted/
├── download_manifest.json
├── Subject 1/
│   ├── Fall backwards/   FallBackwardsS1.avi, cas100001.txt … cas100126.txt, classes.txt
│   ├── Fall forward/     FallForwardS1.avi,  cfs1-00001.txt … cfs1-00191.txt, classes.txt
│   ├── Fall left/
│   ├── Fall Right/
│   ├── Fall sitting/
│   ├── Hop/
│   ├── Kneel/
│   ├── Pick up object/
│   ├── Sit down/
│   └── Walk/
├── Subject 2/ … Subject 10/
```

- **10 subjects × 10 activities = 100 clips**, exactly one `.avi` per folder.
- Folder names come from the dataset authors' Figure 5. Note the inconsistent casing of
  `Fall Right` (capital R) — the ingester matches folder names case- and
  punctuation-insensitively, so it does not depend on that quirk.
- `.avi` names are `<Activity>S<subject>.avi`, e.g. `FallForwardS3.avi`, `WalkS10.avi`.
- The API exposes no folder names at all, so the tree is reconstructed from the `.avi` name.

### Activity → binary label

| Activity folder | Token | Clip label |
|---|---|---:|
| Fall backwards | `FallBackwards` | **1** |
| Fall forward | `FallForward` | **1** |
| Fall left | `FallLeft` | **1** |
| Fall Right | `FallRight` | **1** |
| Fall sitting | `FallSitting` | **1** |
| Hop | `Hop` | 0 |
| Kneel | `Kneel` | 0 |
| Pick up object | `Pickupobject` | 0 |
| Sit down | `SitDown` | 0 |
| Walk | `Walk` | 0 |

---

## 3. Verified label format and class mapping

### 3.1 `classes.txt`

`classes.txt` lists one class name per line; the line index is the class id used by the
per-frame files. Downloaded copies come in exactly two variants, and the split is perfectly
clean:

| Clip type | `classes.txt` | Count | Class map |
|---|---|---:|---|
| Fall activities | `nofall` + `fall` | 50 | `{0: non-fall, 1: fall}` |
| ADL activities | `nofall` only | 50 | `{0: non-fall}` |

So **class id `0` = no fall, class id `1` = fall**. This matches the dataset authors' own
Figure 6 (`classes.txt` shown as `nofall` / `fall`) and the frame files themselves.

The ingester maps **only ids that `classes.txt` declares** — nothing is invented. An ADL clip
that somehow contained a class-1 frame would therefore fail loudly as an undeclared class
instead of being silently reinterpreted.

### 3.2 Per-frame label file

One file per annotated frame, named `<prefix><subject><5 digits>.txt`:

```
cfs300001.txt     ->  0 0.415972 0.236458 0.151389 0.410417
cfs300085.txt     ->  1 0.415000 0.673000 0.163000 0.388000
```

Five whitespace-separated fields, YOLO convention:
`<class_id> <cx> <cy> <w> <h>`, all coordinates normalised to `[0, 1]`.

**Three naming schemes exist inside the same release** and all are handled:

| Scheme | Example | Frame ordinal |
|---|---|---|
| `<prefix><subject><5 digits>` | `cas100064.txt` | `100064 − 1×100000 = 64` |
| `<prefix><subject>-<5 digits>` | `cfs1-00048.txt` | `48` |
| `<prefix><subject><5 digits><letter>` | `cams900140w.txt` | `140` |

- Only `FallForwardS1` and `FallRightS5` use the hyphenated variant.
- Exactly three files carry a stray trailing letter (`sals800096a.txt`, `res800090a.txt`,
  `cams900140w.txt`). No plain-numbered twin exists for any of them, so the letter is a
  filename typo, not a second annotation. The digits still give the correct ordinal; the
  anomaly is logged and recorded in the ingestion summary.

### 3.3 Empirical proof of the mapping

Measured directly on the downloaded files:

| Clip | Label files | class 0 | class 1 | First class-1 ordinal |
|---|---:|---:|---:|---:|
| `Subject 3/Fall forward` | 154 | 84 | 70 | 85 |
| `Subject 6/Fall forward` | 203 | 83 | 120 | 84 |
| `Subject 1/Fall backwards` | 126 | 58 | 68 | 59 |
| `Subject 1/Fall forward` | 191 | 131 | 60 | 132 |
| `Subject 4/Hop` (ADL) | 145 | 145 | 0 | — |
| `Subject 1/Walk` (ADL) | 243 | 243 | 0 | — |
| `Subject 8/Walk` (ADL) | 217 | 217 | 0 | — |
| `Subject 1/Sit down` (ADL) | 188 | 188 | 0 | — |

Across the **whole dataset**: no ADL clip contains a single class-`1` frame, and every fall
clip transitions `0 → 1` exactly once and never returns to `0`. That is the proof that
`1 = fall`, not an inference from the folder name.

### 3.3.1 Frame-index alignment is proven, not assumed

The `.png` frames in the release are numbered with the same ordinal as the `.txt` labels.
Comparing three of them against decoded `.avi` frames (`Subject 3/Fall forward`, 153 decoded
frames) gives:

| PNG | Mean abs diff vs `avi[N−1]` | vs `avi[N]` |
|---|---:|---:|
| `cfs300085.png` | **2.62** (best over ±6 frames) | 3.61 |
| `cfs300150.png` | **2.68** (best over ±6 frames) | 2.92 |

The minimum sits at `avi_index = ordinal − 1` for both, and the search over a ±6-frame
window puts no other frame lower. So **label ordinal `N` describes decoded frame `N−1`**,
which is exactly the mapping the ingester applies.

### 3.4 What the label actually marks — read this before interpreting the metrics

The bounding-box centre `cy` for `Subject 3/Fall forward` moves from **0.23** (person
standing, box top at 0.05) to **0.75** (person on the floor, box bottom at 0.99). Class `1`
begins at ordinal 85, when `cy` is already ≈ 0.67.

In other words the dataset annotates **"the person is on the ground"**, not "the person is
mid-fall". The descent itself (roughly frames 61–84 in that clip) is still labelled `0`.

Consequences:

- The model learns to recognise the **fallen state**, which is what an alert needs.
- Windows that end mid-descent are correctly labelled non-fall, so a "fall in progress" is
  not detectable earlier than the dataset says it happened. Do not claim lead time.
- ADL clips that put the subject low (Sit down, Kneel, Pick up object) are the hard
  negatives, and they are labelled `0` throughout — which is exactly the discrimination the
  task needs.

### 3.5 Frame-count alignment

The decoded `.avi` frame count and the highest label ordinal can differ by one or two
frames (e.g. `FallForwardS3.avi` decodes to 153 frames while labels run to ordinal 154).
The ingester:

1. reads every label file and records its ordinal;
2. for each decoded frame `i`, uses the annotation for ordinal `i + 1` when present;
3. **carries the previous annotation forward** across unannotated frames (annotators stop
   writing files at the end of some clips and the subject's state does not change there);
4. defaults frames *before* the first annotation to `0`;
5. logs every mismatch (`decoded N frames but the last label file is ordinal M`) and records
   it in `ingestion_summary.json`.

An empty label file is treated as an annotation gap, never as class 0.

---

## 4. Ingestion

```bash
# 1) fetch clips + labels (~136 MB)
./run.sh caucafall-download

# 2) smoke test on two clips
./run.sh caucafall --limit 2 --out-dir data/processed/caucafall_smoke

# 3) full ingestion
./run.sh caucafall

# other useful flags
./run.sh caucafall --dry-run                 # parse labels, no MediaPipe
./run.sh caucafall --subjects 1,2            # subset
./run.sh caucafall --activities FallForward,Walk
./run.sh caucafall --overwrite               # replace existing outputs
```

### 4.1 What the ingester guarantees

| Guarantee | How |
|---|---|
| **Train/serve parity** | Uses `ai.pose.pose_estimator.PoseEstimator` in VIDEO mode and the unchanged `PosePreprocessor` (`FEATURE_SPEC_VERSION = "1.0.0"`, 145-D). No feature is computed here. |
| **Group-disjoint splitting is meaningful** | `group_id` is the **subject only**: `caucafall_s01` … `caucafall_s10`. All ten clips of a subject share one group, so a person can never appear in two splits. |
| **Provenance reads `real`** | No `group_id`, source path or sidecar field contains the token `synthetic`. |
| **Timeline stays aligned** | Frames with no detected pose become zero landmark rows with `visibility = 0`; they are never dropped, so `frame_labels[i]` always describes frame `i`. |
| **Labels are the dataset's own** | Class ids come from `classes.txt` + the per-frame files. The activity name is only used for the clip-level label and for grouping, never to synthesise a per-frame timeline. |
| **Privacy** | Only `(T, 33, 4)` float32 arrays and JSON metadata are written. No frame, image or video is ever persisted. |

### 4.2 Output

```
data/processed/caucafall/
├── fall/
│   ├── caucafall_s01__fall_backwards.npy   (T, 33, 4) float32
│   ├── caucafall_s01__fall_backwards.json  label, group_id, frame_labels, stats
│   └── … 50 fall clips
├── non_fall/
│   └── … 50 ADL clips
├── manifest.csv
└── ingestion_summary.json
```

Sidecar fields: `label`, `group_id`, `source`, `subject`, `activity`, `dataset`,
`dataset_version`, `dataset_doi`, `frames`, `landmark_shape`, `synthetic` (always `false`),
`frame_labels` (per-frame 0/1 list), `positive_frames`, `pose_detected_frames`,
`pose_detection_rate`, `decoded_frames`, `annotation_stats`, `alignment_stats`.

`manifest.csv` columns: `group_id, subject, activity, label, frames, fall_frames,
pose_detected_frames, pose_detection_rate, video, npy`.

---

## 5. Ingestion results

Measured on the full v5 release on 2026-11-29 (MediaPipe `pose_landmarker_lite`, project
defaults, `stride = 1`).

### 5.1 Corpus

| Metric | Value |
|---|---:|
| Clips | 100 |
| Subjects | 10 |
| Activities | 10 (5 fall, 5 ADL) |
| Files downloaded | 20,199 (100 `.avi` + 20,099 `.txt`) |
| Download size | 135.8 MB |
| Decoded frames | **19,877** |
| Fall frames | **6,317 (31.8 %)** |
| Non-fall frames | 13,560 (68.2 %) |
| Pose detected | **16,995 frames (85.5 %)** |
| Clips skipped | 0 |
| Output size | 11 MB of `.npy` + `.json` |

Every clip decoded exactly one frame fewer than its highest label ordinal, which is why the
frame count is 19,877 against 19,999 label files. The mapping `frame i → ordinal i+1` (see
§3.3.1) accounts for that exactly.

### 5.2 Per-activity

| Activity | Clips | Frames | Fall frames | Fall % | Pose detection |
|---|---:|---:|---:|---:|---:|
| Fall backwards | 10 | 2,040 | 1,344 | 65.9 | 97.3 % |
| Fall forward | 10 | 1,694 | 1,052 | 62.1 | 70.8 % |
| Fall left | 10 | 1,837 | 1,236 | 67.3 | 76.8 % |
| Fall right | 10 | 1,864 | 1,283 | 68.8 | 77.7 % |
| Fall sitting | 10 | 2,161 | 1,402 | 64.9 | 87.5 % |
| Hop | 10 | 1,767 | 0 | 0.0 | 96.4 % |
| Kneel | 10 | 2,116 | 0 | 0.0 | 90.6 % |
| Pick up object | 10 | 2,052 | 0 | 0.0 | 70.7 % |
| Sit down | 10 | 2,085 | 0 | 0.0 | 91.7 % |
| Walk | 10 | 2,261 | 0 | 0.0 | 91.9 % |

### 5.3 Per-subject — and the lighting confound

The dataset was recorded under three lighting conditions, and **pose detection tracks
lighting far more than anything else**. This is the single most important number in this
document.

| Subject | Lighting (per `Dataset details.xlsx`) | Frames | Pose detection | Fall frames % |
|---|---|---:|---:|---:|
| s01 | 210 lux natural | 1,644 | 91.4 % | 18.9 |
| s02 | 203 lux natural | 1,460 | 94.9 % | 27.7 |
| s03 | 218 lux natural | 1,910 | 83.1 % | 29.1 |
| s04 | 221 lux natural | 1,854 | 94.6 % | 32.7 |
| s05 | 127 lux artificial | 2,196 | 86.3 % | 35.7 |
| **s06** | **0 lux (no light)** | 2,150 | **74.5 %** | 33.9 |
| s07 | 125 lux artificial | 1,938 | 96.5 % | 36.0 |
| **s08** | **0 lux (no light)** | 2,115 | **57.0 %** | 33.0 |
| s09 | 128 lux artificial | 2,132 | 94.4 % | 30.3 |
| s10 | 130 lux artificial | 2,478 | 87.9 % | 35.8 |

The two 0-lux recordings lose 25–43 % of their frames to pose dropout even though the clips
are otherwise normal. `pose_landmarker_lite` is the only pose asset the project ships, and
train/serve parity forbids swapping it for training only.

---

## 6. Training and held-out evaluation

### 6.1 Setup

| Setting | Value |
|---|---|
| Feature contract | `FEATURE_SPEC_VERSION = "1.0.0"`, 145-D, unchanged |
| Window | 30 frames, stride 10 |
| Windows | 1,743 total — train 1,020 / val 413 / test 310 |
| Split | group-disjoint by **subject** |
| Train subjects | s02, s03, s04, s05, s08, s09 |
| Validation subjects | s06, s10 |
| Test subjects | s01, s07 |
| Threshold | `FALLGUARD_CONFIDENCE_THRESHOLD = 0.80` (project default) |
| Class weights | inverse frequency (`{0: 0.737, 1: 1.555}`) |

Both classes are present in every split. Positive rate: train 32.2 %, val 35.6 %,
test 28.1 %.

### 6.2 Held-out test results

| Model | Params | Accuracy | Precision | Recall | F1 | Specificity | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 56,453 | 0.9710 | 0.9643 | 0.9310 | 0.9474 | 0.9865 | 81 | 3 | 220 | 6 |
| BiLSTM | 112,261 | **0.9839** | **0.9767** | **0.9655** | **0.9711** | 0.9910 | 84 | 2 | 221 | 3 |

Confusion matrices (rows = truth `[non-fall, fall]`, columns = prediction):

```
LSTM    [[220,   3],        BiLSTM  [[221,   2],
         [  6,  81]]                 [  3,  84]]
```

BiLSTM wins on every aggregate metric at roughly twice the parameter count.

### 6.3 Per-subject test breakdown (threshold 0.80)

| Subject | Windows | Fall windows | Recall | Precision | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|
| caucafall_s01 | 140 | 24 | 0.8750 | 0.9130 | 0.9828 | 0.8936 |
| caucafall_s07 | 170 | 63 | 0.9524 | 0.9836 | 0.9907 | 0.9677 |

BiLSTM: s01 recall 0.9167 / F1 0.9167, s07 recall 0.9841 / F1 0.9920.

### 6.4 The number that matters more than the aggregate

The test split happens to contain the two best-lit subjects (s01 91.4 %, s07 96.5 % pose
detection). The **validation** split contains one of the two 0-lux recordings, and there the
model is much weaker:

| Model | Subject | Windows | Fall windows | Recall | Precision | Specificity | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| LSTM | caucafall_s06 (0 lux) | 189 | 65 | **0.5538** | 0.9730 | 0.9919 | 29 |
| LSTM | caucafall_s10 | 224 | 82 | 0.9024 | 0.9024 | 0.9437 | 8 |
| BiLSTM | caucafall_s06 (0 lux) | 189 | 65 | **0.4615** | 0.9375 | 0.9839 | 35 |
| BiLSTM | caucafall_s10 | 224 | 82 | 0.9024 | 0.9610 | 0.9789 | 8 |

**In near-total darkness the model misses roughly half of the falls.** It is
conservative — precision stays at 0.94–0.97 — so this is a recall failure, not a
false-alarm failure. The aggregate 0.9474 / 0.9711 F1 on the test split does not include
this condition, and quoting it alone would be misleading.

This is also why the validation-optimal threshold (0.60, validation F1 0.8977) is *worse*
than the default 0.80 on the test split: the operating point is being pulled down by a
subject the test split does not contain. Both facts are reported rather than tuned away.

### 6.5 Threshold behaviour (LSTM, validation split only)

| Threshold | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0.10 | 0.8983 | 0.8035 | 0.9456 | 0.8688 |
| 0.30 | 0.9201 | 0.8519 | 0.9388 | 0.8932 |
| 0.50 | 0.9225 | 0.8616 | 0.9320 | 0.8954 |
| **0.60** | 0.9249 | 0.8718 | 0.9252 | **0.8977** |
| 0.80 | 0.8886 | 0.9244 | 0.7483 | 0.8271 |
| 0.95 | 0.9007 | 0.9907 | 0.7279 | 0.8392 |

The validation curve is flat between 0.10 and 0.65 and falls off a cliff at 0.70, which is
where the dark subject's falls stop clearing the threshold.

### 6.6 Latency

Per-window inference on CPU, measured with Keras `model.predict()` at batch size 1, so the
figure includes framework call overhead and is an **upper bound**, not a throughput claim:
LSTM 139 ms mean / 126 ms p50 / 176 ms p95; BiLSTM 139 ms / 131 ms / 170 ms.

### 6.7 Artefacts

```
reports/caucafall_evaluation.json      full JSON: sweeps, operating points, per-subject rows
reports/caucafall_evaluation.md        the tables above
reports/caucafall_threshold_sweep.json LSTM validation-only sweep
reports/evaluation_metrics.json        LSTM held-out metrics (dataset_kind = "real")
reports/evaluation_classification_report.txt
reports/evaluation_confusion_matrix.png
models/caucafall_lstm.keras   + .meta.json   dataset.synthetic = false, evaluation.dataset_kind = "real"
models/caucafall_bilstm.keras + .meta.json
```

The synthetic artefacts from the earlier smoke test remain separately prefixed
`SYNTHETIC_*`, so no smoke-test number can be mistaken for this benchmark.

### 6.8 How to reproduce

```bash
./run.sh caucafall-download
./run.sh caucafall
python scripts/train.py --data data/processed/caucafall --architecture lstm   --epochs 60 --output models/caucafall_lstm.keras
python scripts/train.py --data data/processed/caucafall --architecture bilstm --epochs 60 --output models/caucafall_bilstm.keras
./run.sh tune --model models/caucafall_lstm.keras --data data/processed/caucafall --min-recall 0.90 --output reports/caucafall_threshold_sweep.json
./run.sh caucafall-evaluate --data data/processed/caucafall \
    --model lstm=models/caucafall_lstm.keras \
    --model bilstm=models/caucafall_bilstm.keras \
    --output reports/caucafall_evaluation.json
```

### 6.9 Disclaimer

**FallGuard AI is a research prototype, not a medical device.** It does not diagnose or
treat any condition and must not be relied on as the sole means of detecting a fall. Every
alert requires human verification. The numbers above describe this pipeline on this
dataset, in this environment, at this threshold — they are not a product claim.

---

### 6.10 Optional disk cleanup

The `.png` frames are **not downloaded by default**. If you used `--include-frames`, the
frames are redundant once the `.npy` landmarks exist. Nothing is deleted automatically —
run this yourself after checking the ingestion summary:

```bash
# Inspect first
find data/raw/caucafall/extracted -name '*.png' | wc -l
du -sh data/raw/caucafall/extracted

# Delete the redundant frames (keeps .avi + .txt, which the ingester needs to re-run)
find data/raw/caucafall/extracted -name '*.png' -delete
```

Keep `data/raw/caucafall/extracted/*.avi` and `*.txt` if you want to re-run ingestion with a
different stride or a different pose model — the landmarks cannot be regenerated from `.npy`
files alone.

---

## 7. Reproduction checklist

```bash
./run.sh caucafall-download                    # ~136 MB, resumable
./run.sh caucafall --dry-run                   # verify the label schema
./run.sh caucafall --limit 2 --out-dir /tmp/smoke
python -c "import numpy as np,glob; a=np.load(sorted(glob.glob('/tmp/smoke/*/*.npy'))[0]); print(a.shape, a.dtype)"
./run.sh caucafall                             # full ingestion
```

Expected smoke output: `(T, 33, 4)` float32 with `T` equal to the decoded frame count.

---

## 8. UR Fall Detection — external cross-dataset benchmark

### 8.1 Why a second dataset

CAUCAFall is a single fixed side view from one laboratory. A model that only scores well
there may have learned the room, the camera height or the subject's clothing. UR Fall is a
different room, a different camera and a different frame rate, so it is a **zero-shot
external test set**:

* it is **never trained on**;
* it is **never used to choose a model or a threshold**;
* the threshold comes from each CAUCAFall fold's own validation split and is applied
  unchanged.

### 8.2 Source and files

* Dataset: **UR Fall Detection** (University of Rzeszów)
* Page: `https://fenix.ur.edu.pl/~mkepski/ds/uf.html`
* Files used: camera-0 RGB only
  * `fall-01-cam0.mp4` … `fall-30-cam0.mp4` (30 fall sequences)
  * `adl-01-cam0.mp4` … `adl-40-cam0.mp4` (40 activities of daily living)
  * `urfall-cam0-falls.csv`, `urfall-cam0-adls.csv` (per-frame annotations)
* Citation: B. Kwolek, M. Kepski, *Human fall detection on embedded platform using depth
  maps and wireless accelerometer*, Computer Methods and Programs in Biomedicine,
  117(3):489–501, 2014.

Download (resumable, verifies the server's `Content-Length`):

```bash
./run.sh urfall-download                 # ~85 MB, 70 clips + 2 CSVs
python scripts/download_urfall.py --check-only
```

If the university server is unreachable, place the files manually in
`data/raw/ur_fall/` and continue with the ingester. The downloader writes
`data/raw/ur_fall/download_manifest.json` with the URL, byte count and status of every
file; it never invents a file.

### 8.3 Verified label semantics (inspected on the real CSVs, 2026-11-29)

The CSVs have **no header**. Each row is:

```
sequence, frame, label, <8 accelerometer / sensor columns>
```

`label` takes exactly three values:

| raw label | meaning | falls CSV frames | ADL CSV frames |
|---:|---|---:|---:|
| `-1` | not lying / no fall in progress | 1191 | 6259 |
| `0`  | fall transition (going down) | 900 | 819 |
| `1`  | lying (on the ground, or deliberately on a bed/floor) | 903 | 1470 |

The ADL files are **not** all negative: `adl-10`, `adl-11`, `adl-21`–`adl-23` and
`adl-30`–`adl-40` contain `0`/`1` frames because those activities are deliberate
lying-down / getting-up. For an event detector those are **hard negatives**: no fall
occurred, the person chose to lie down.

### 8.4 Binary mapping rule

The ingester keeps the dataset's raw labels in the sidecar (`raw_frame_labels`) and writes
a binary `frame_labels` timeline:

* **fall sequences**: a frame is positive when its raw label is in `--positive-labels`
  (default `0,1` = falling + lying). This matches CAUCAFall's *fallen-state* annotation.
* **ADL sequences**: every frame is negative, including the deliberate lying activities.

A sensitivity run with `--positive-labels 1` (lying only) is also reported; it excludes
the short falling transition and is expected to have lower recall. Both policies are
computed from `raw_frame_labels`, so no re-extraction is needed to switch.

### 8.5 Ingestion

```bash
./run.sh urfall --dry-run                 # inspect raw label counts, no MediaPipe
./run.sh urfall --limit 2                 # smoke test on two clips
./run.sh urfall                           # full ingestion
python scripts/prepare_urfall.py --positive-labels 1 --out-dir data/processed/ur_fall_lying
```

Output layout:

```
data/processed/ur_fall/
├── fall/urfall_fall_01.npy + .json
├── non_fall/urfall_adl_01.npy + .json
├── manifest.csv
└── ingestion_summary.json
```

`group_id` is `urfall_fall_01` … `urfall_adl_40`; it never contains `synthetic`. The
ingester uses the same `PoseEstimator` as CAUCAFall and live serving, so the landmarks are
directly comparable. Pose-less frames are kept as zero rows with `visibility = 0`, exactly
like the CAUCAFall ingester.

**Measured ingestion (2026-11-29):** 70/70 sequences, 30 fall + 40 ADL, **11,936 frames**,
1,803 positive frames (15.1 %), **69.4 % pose detection**, 0 skipped. The lower detection
rate than CAUCAFall is expected: UR Fall camera 0 is a wider, differently mounted shot with
more occlusion.

### 8.6 Zero-shot evaluation

```bash
./run.sh cross-dataset
```

This loads the per-fold checkpoints written by `./run.sh caucafall-cv --save-models
models/cv_caucafall`, applies each fold's validation threshold unchanged, and writes
`reports/urfall_external_evaluation.{json,md}`. The report includes:

* in-domain CAUCAFall 5-fold `mean ± std`;
* cross-domain UR Fall `mean ± std` for the primary (`falling+lying`) and sensitivity
  (`lying_only`) policies;
* per-fold rows and sequence-level outcomes (fall sequences detected, ADL false alarms).

**Measured result** — primary policy (`falling + lying`), `mean ± std` over the 5 checkpoints:

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC | fall seqs | ADL false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.7677 ± 0.1056 | 0.3352 | 0.2887 | 0.2687 ± 0.0525 | 0.8434 | 0.6133 ± 0.0417 | 0.2839 | 13/30 | 19/40 |
| + aug, LSTM | 0.7716 ± 0.1080 | 0.3477 | 0.2915 | 0.2830 ± 0.0666 | 0.8474 | 0.6336 ± 0.0198 | 0.3331 | 14/30 | 19/40 |
| + aug, BiLSTM | 0.7581 ± 0.1229 | 0.3467 | 0.3465 | 0.3018 ± 0.0478 | 0.8231 | 0.6370 ± 0.0409 | 0.3314 | 16/30 | 21/40 |

Sensitivity policy (`lying` only): F1 0.3264 / 0.3519 / 0.3597, ROC-AUC 0.8134 / 0.8300 / 0.8507.

### 8.7 Domain shift, stated honestly

* **Frame rate:** CAUCAFall is ~23 FPS, UR Fall camera 0 is 30 FPS. Windows are fixed at
  30 frames, so a UR Fall window spans ~1.0 s and a CAUCAFall window ~1.3 s.
* **Camera:** different room, lens, height and mounting. Landmarks are normalised, but
  occlusion and foreshortening differ.
* **Annotation:** CAUCAFall marks the fallen state; UR Fall marks not-lying / falling /
  lying. The `falling+lying` policy is the closest match.
* **Result: in-domain F1 ≈ 0.88 → cross-domain 0.27–0.30.** Precision is the casualty
  (0.93 → 0.34): UR Fall's ADL set contains deliberate lying, which a CAUCAFall-trained model
  reads as a fallen state. Ranking transfers far better than the operating point (ROC-AUC
  0.61–0.64 primary, 0.81–0.85 lying-only), so this is domain shift and label definition, not
  a broken model.
* **A cross-domain drop is expected. It is reported, not hidden, and no UR Fall number is used
  to improve the model.** Doing so would end its usefulness as external evidence.

---

## 9. Low-light enhancement — measured A/B

### 9.1 What it does

`ai/pose/low_light.py` measures the frame's Rec. 601 luminance. Only when it is below
`FALLGUARD_LOW_LIGHT_THRESHOLD` (default `85/255`) does it apply:

1. CLAHE on the LAB `L` channel (local contrast, colour preserved);
2. an adaptive gamma lift bounded by `FALLGUARD_LOW_LIGHT_GAMMA_MAX`.

Otherwise the frame is returned unchanged. It is wired **inside** `PoseEstimator.process`,
before MediaPipe, so offline ingestion and live inference use the same path.

**The default is on:** `FALLGUARD_LOW_LIGHT_ENHANCEMENT=true`, threshold `85`. This was a
measured decision, not a guess — see §9.3. Set the flag to `false` to restore the exact
pre-enhancement path.

### 9.2 Reproduce

```bash
./run.sh lowlight-ab                       # s06 + s08 (0 lux) vs s01 (210 lux)
python scripts/ab_low_light.py --subjects 6,8 --well-lit 1 --threshold 85 \
  --output reports/lowlight_ab_t85.json
python scripts/ab_low_light.py --subjects 5,9 --well-lit 1 --threshold 85 \
  --output reports/lowlight_ab_midlight.json
python scripts/ab_low_light.py --max-frames 120   # quick smoke test
```

The script decodes each frame once and feeds it to two independent estimators (OFF and ON),
so the only difference is the enhancer. It reports pose-detection rate, mean luminance,
share of enhanced frames, and mean/p95 pose latency. Output:
`reports/lowlight_ab*.{json,md}`.

### 9.3 Result — threshold 60 never fires, 85 does

CAUCAFall's "0 lux" clips are **not** near-zero: camera auto-gain lifts them to a mean
luminance of **69.6/255**. At the original default of 60 the enhancer therefore touched
**0.0 %** of frames and the A/B was a no-op (66.54 % vs 66.54 % pose detection).

At threshold **85**, which actually engages on those clips:

| group | subjects | clips | frames | mean luminance | frames enhanced | OFF pose rate | ON pose rate | delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dark, fall activities | s06, s08 | 10 | 2,141 | 69.6 | 100 % | 0.6025 | **0.7338** | **+13.12 pp** |
| dark, non-fall activities | s06, s08 | 10 | 2,124 | 69.6 | 100 % | 0.7288 | 0.7505 | +2.17 pp |
| dark, all | s06, s08 | 20 | 4,265 | 69.6 | 100 % | 0.6654 | **0.7421** | **+7.67 pp** |
| mid-light control | s05, s09 | 20 | 4,328 | 86–89 | 6.3 % | 0.9032 | 0.9016 | −0.16 pp |
| well-lit control | s01 | 10 | 1,644 | 101.5 | 0 % | 0.9142 | 0.9142 | 0.00 pp |

The gain concentrates on the **dark fall clips**, which is exactly the case that matters:
the frames where the model must see the body going down. The well-lit control is untouched
(0 % of frames enhanced) and the mid-light subjects change by −0.16 pp, i.e. noise.

**Latency.** The ON estimator is always measured second, so its raw delta carries an ~8 ms
ordering bias (measured on the well-lit control, where 0 % of frames were enhanced:
+8.15 ms). Subtracting it gives an **enhancement cost of ≈3.5 ms/frame**.

Per-clip effects are mixed: the largest gains are `s06 Fall left +67.2 pp`,
`s08 Fall left +50.5 pp`, `s08 Pick up object +33.1 pp`; the largest regressions are
`s08 Kneel −10.2 pp`, `s06 Hop −8.6 pp`, `s06 Fall right −7.4 pp`. The aggregate and,
more importantly, the fall-activity gain are positive and the lit scenes are unaffected.

**Decision:** enabled by default at threshold 85, because the dark fall-clip gain is large
(+13.1 pp), the lit controls do not degrade, and the cost is ~3.5 ms/frame. Full per-clip
tables: `reports/lowlight_ab_t85.md` and `reports/lowlight_ab_midlight.md`; the no-op
threshold-60 run is kept as evidence in `reports/lowlight_ab.md`.

---

## 10. Skeleton and temporal augmentation

`ai/training/augmentation.py` operates on **raw** `(T, 33, 4)` landmarks, before
`PosePreprocessor`, so normalised coordinates and kinematic angles are recomputed from the
augmented pose:

| operation | what it does | why |
|---|---|---|
| mirror | `x -> 1 - x` **and** swap every left/right MediaPipe index pair | a left fall is still a fall; mirroring without the swap teaches false anatomy |
| jitter | small Gaussian noise on visible `x, y, z`, clipped to range | detector noise tolerance |
| dropout | zeroes a short frame burst or a landmark subset, `visibility = 0` preserved | real dark-room / occlusion failures |
| speed | 0.85×–1.15× temporal resampling with aligned `frame_labels` | bridges 23 FPS CAUCAFall vs 30 FPS UR Fall / webcam |

**Leakage rule:** augmentation is applied to the **training groups only**, *after* the
group-disjoint split. `train_model` selects the training groups, calls
`assert_only_groups`, augments, and rebuilds only the training windows. Validation and
test are never rebuilt or augmented. The metadata sidecar records
`augmentation.train_groups`, `train_windows_before` and `train_windows_after`.

Enable with `./run.sh train --augment` or `FALLGUARD_AUGMENT_TRAINING=true`. The default is
off for backward compatibility.

---

## 11. Five-fold Leave-2-Subjects-Out CV

```bash
./run.sh caucafall-cv --save-models models/cv_caucafall
```

* 10 subjects, 5 folds, 2 held-out test subjects per fold;
* 2 validation subjects per fold (threshold selection only);
* the remaining 6 subjects train the model;
* every subject is held out exactly once — asserted in `ai/training/cv.py`;
* models: baseline LSTM, augmented LSTM, augmented BiLSTM;
* thresholds: best-F1 on each fold's validation split, applied unchanged to test;
* output: `reports/caucafall_5fold_cv.{json,md}` with per-fold, per-subject and
  `mean ± std` aggregate metrics (accuracy, precision, recall, F1, specificity,
  ROC-AUC, PR-AUC).

The per-fold checkpoints are what `./run.sh cross-dataset` scores on UR Fall.

### 11.1 Fold assignment (seed `20240917`)

| fold | test (held out) | validation | train |
|---:|---|---|---|
| 0 | s10, s07 | s06, s04 | s01, s02, s03, s05, s08, s09 |
| 1 | s06, s04 | s08, s03 | s01, s02, s05, s07, s09, s10 |
| 2 | s08, s03 | s02, s09 | s01, s04, s05, s06, s07, s10 |
| 3 | s02, s09 | s05, s01 | s03, s04, s06, s07, s08, s10 |
| 4 | s05, s01 | s10, s07 | s02, s03, s04, s06, s08, s09 |

### 11.2 Results — `mean ± std` over the 5 folds (test windows)

| model | accuracy | precision | recall | F1 | specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.9324 ± 0.0483 | 0.9346 ± 0.0541 | 0.8583 ± 0.1602 | **0.8832 ± 0.0967** | 0.9667 ± 0.0296 | 0.9730 ± 0.0228 | 0.9337 ± 0.0489 |
| augmented LSTM | 0.9287 ± 0.0448 | 0.9313 ± 0.0479 | 0.8507 ± 0.1673 | 0.8755 ± 0.0980 | 0.9639 ± 0.0292 | 0.9732 ± 0.0242 | 0.9355 ± 0.0505 |
| augmented BiLSTM | 0.9234 ± 0.0464 | 0.9148 ± 0.0698 | 0.8619 ± 0.1717 | 0.8718 ± 0.0960 | 0.9501 ± 0.0508 | 0.9752 ± 0.0240 | 0.9447 ± 0.0481 |

### 11.3 Per-fold detail

| fold | test | model | thr | F1 | recall | precision | ROC-AUC |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | s10, s07 | baseline LSTM | 0.45 | 0.9527 | 0.9724 | 0.9338 | 0.9961 |
| 0 | s10, s07 | augmented LSTM | 0.55 | 0.9311 | 0.9793 | 0.8875 | 0.9955 |
| 0 | s10, s07 | augmented BiLSTM | 0.15 | 0.8923 | 1.0000 | 0.8056 | 0.9948 |
| 1 | s06, s04 | baseline LSTM | 0.40 | 0.8465 | 0.8571 | 0.8361 | 0.9565 |
| 1 | s06, s04 | augmented LSTM | 0.10 | 0.8750 | 0.8824 | 0.8678 | 0.9611 |
| 1 | s06, s04 | augmented BiLSTM | 0.20 | 0.8655 | 0.8655 | 0.8655 | 0.9696 |
| 2 | s08, s03 | baseline LSTM | 0.75 | 0.7086 | 0.5487 | 1.0000 | 0.9368 |
| 2 | s08, s03 | augmented LSTM | 0.75 | 0.6860 | 0.5221 | 1.0000 | 0.9319 |
| 2 | s08, s03 | augmented BiLSTM | 0.75 | 0.6936 | 0.5310 | 1.0000 | 0.9313 |
| 3 | s02, s09 | baseline LSTM | 0.70 | 0.9508 | 0.9560 | 0.9457 | 0.9827 |
| 3 | s02, s09 | augmented LSTM | 0.90 | 0.9385 | 0.9231 | 0.9545 | 0.9829 |
| 3 | s02, s09 | augmented BiLSTM | 0.85 | 0.9392 | 0.9341 | 0.9444 | 0.9836 |
| 4 | s05, s01 | baseline LSTM | 0.70 | 0.9574 | 0.9574 | 0.9574 | 0.9928 |
| 4 | s05, s01 | augmented LSTM | 0.85 | 0.9468 | 0.9468 | 0.9468 | 0.9949 |
| 4 | s05, s01 | augmented BiLSTM | 0.90 | 0.9684 | 0.9787 | 0.9583 | 0.9965 |

### 11.4 Honest reading

* **Fold 2 is the hard fold** (test s08 + s03): F1 drops to ~0.71 for every model and recall
  to ~0.53, while precision stays at 1.00. s08 is one of the 0-lux subjects, so this is the
  low-light generalisation gap showing up in-domain, not a training bug.
* **Augmentation does not help on aggregate.** Baseline LSTM F1 0.8832 ± 0.0967 vs augmented
  0.8755 ± 0.0980 vs augmented BiLSTM 0.8718 ± 0.0960. The differences are well inside the
  fold-to-fold spread (±0.096), so the honest conclusion is *no measurable gain*, and the
  augmentation default stays **off**. It remains available via `--augment` for anyone who
  wants to retest it on a larger corpus.
* **ROC-AUC is high and stable** (0.973–0.975) while F1 varies more, which is the expected
  signature of threshold sensitivity, not of a ranking failure. Thresholds chosen on the
  validation split range from 0.10 to 0.90 across folds.
* Total runtime for all 15 fits: **934 s** on CPU (16 threads).


---

## 12. Real CPU benchmark

```bash
# Rebuild the benchmark clip: 580 real frames from two CAUCAFall recordings
python - <<'PY'
import cv2
from pathlib import Path
srcs = [Path('data/raw/caucafall/extracted/Subject 10/Pick up object/PickupobjectS10.avi'),
        Path('data/raw/caucafall/extracted/Subject 10/Fall sitting/FallSittingS10.avi')]
out = Path('data/raw/benchmarks/caucafall_400f.avi')
out.parent.mkdir(parents=True, exist_ok=True)
writer = None
for src in srcs:
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))
        writer.write(frame)
    cap.release()
if writer is not None:
    writer.release()
PY

# Real Keras checkpoint, real MediaPipe, real frames
FALLGUARD_MODEL_BACKEND=keras \
FALLGUARD_MODEL_PATH=models/caucafall_lstm_v2.keras \
FALLGUARD_MODEL_METADATA_PATH=models/caucafall_lstm_v2.meta.json \
python scripts/benchmark.py --source data/raw/benchmarks/caucafall_400f.avi \
  --frames 400 --backend keras --output reports/benchmark_real_cpu.json
```

400 real frames, low-light enhancement on, 16-thread CPU, no GPU:

| stage | mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| pose (MediaPipe) | 49.7 ms | 44.2 ms | 80.1 ms | 121.4 ms |
| preprocess (145-D) | 0.7 ms | 0.8 ms | 1.4 ms | 2.0 ms |
| inference (Keras LSTM, batch 1) | 95.9 ms | 121.1 ms | 193.2 ms | 211.0 ms |
| **total per frame** | **146.3 ms** | 159.6 ms | 255.6 ms | 282.2 ms |

**≈6.8 FPS end-to-end** (58.5 s for 400 frames). Repeated runs on the same machine gave
**5.9–7.4 FPS** (135–169 ms) depending on background load, so treat 6.8 as the centre.

Inference dominates, not pose: a single-window `model.predict()` at batch size 1 is mostly
framework call overhead (the LSTM has 56,453 params). Throughput work should target batching or
a TFLite export, not a smaller network. 6.8 FPS is enough for an event detector that needs a
~1 s window; it is not enough for smooth video, and the bounded monitor queue drops frames by
design when inference lags.

Absolute numbers are machine-specific. The ratios are the transferable part.

---

## 13. Train/serve parity of the enhancer, and the promoted checkpoint

### 13.1 Why this check exists

Enhancement is on by default, so a checkpoint trained on **non-enhanced** landmarks would be
served enhanced frames. That is a silent distribution shift. `scripts/check_lowlight_parity.py`
measures it instead of assuming it is harmless:

```bash
./run.sh lowlight-parity --subject caucafall_s06 --fold 1
./run.sh lowlight-parity --subject caucafall_s08 --fold 2
```

It builds windows from both corpora for one subject the checkpoint never saw, scores them at
the threshold that checkpoint chose on its own validation split (not re-tuned), and reports the
metric delta plus the raw feature shift.

### 13.2 Result

| subject | fold | input | recall | precision | F1 | mean p(fall) |
|---|---:|---|---:|---:|---:|---:|
| s06 (0 lux) | 1 | original | 0.7692 | 0.7576 | 0.7634 | 0.2682 |
| s06 (0 lux) | 1 | **enhanced** | **0.8308** | 0.7200 | 0.7714 | 0.3285 |
| s08 (0 lux) | 2 | original | 0.4921 | 1.0000 | 0.6596 | 0.4360 |
| s08 (0 lux) | 2 | **enhanced** | **0.6349** | 0.9302 | 0.7547 | 0.4418 |

**s06 recall +6.15 pp, s08 recall +14.29 pp.** Re-extracting the whole corpus with enhancement
on raises pose detection from 85.5 % to **87.0 %** with the same 19,877 frames and 6,317 fall
frames (`data/processed/caucafall_enhanced/ingestion_summary.json`).

The enhanced features are *better* for the model on dark subjects, not merely more numerous, so
the promoted checkpoint is trained on the enhanced corpus.

### 13.3 Promoted checkpoint

```bash
./run.sh promote --data data/processed/caucafall_enhanced \
  --architecture lstm --epochs 60 --output models/caucafall_lstm_v2.keras
```

| property | value |
|---|---|
| architecture | baseline LSTM, 56,453 params (5-fold CV winner) |
| training corpus | `data/processed/caucafall_enhanced` (low-light enhancement on) |
| train / val / test windows | 1,020 / 413 / 310, subjects s02–s05,s08,s09 / s06,s10 / s01,s07 |
| threshold | **0.90**, best F1 on **validation only** (val F1 0.9158, recall 0.8503) |
| test, scored once at that threshold | **F1 0.9647, recall 0.9425, precision 0.9880** |
| sidecar | `serving.confidence_threshold = 0.90`, `serving.threshold_source = "validation_best_f1"` |

```dotenv
FALLGUARD_MODEL_PATH=models/caucafall_lstm_v2.keras
FALLGUARD_MODEL_METADATA_PATH=models/caucafall_lstm_v2.meta.json
FALLGUARD_CONFIDENCE_THRESHOLD=0.90
```

**Caveat:** if an operator sets `FALLGUARD_LOW_LIGHT_ENHANCEMENT=false`, this checkpoint is then
served out-of-distribution on dark frames. The parity table above says original landmarks still
work (recall 0.77 / 0.49), but they are worse. Turning the enhancer off is supported, not free.
