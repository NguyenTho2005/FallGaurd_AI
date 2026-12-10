# USE.md — Hướng dẫn sử dụng FallGuard AI

> **Cảnh báo quan trọng:** FallGuard AI là **prototype** phát hiện *khả năng* té ngã từ dữ liệu pose camera. Đây **không phải thiết bị y tế**, không chẩn đoán, không thay thế dịch vụ cấp cứu hay giám sát của con người. Mọi cảnh báo đều cần con người kiểm tra trực tiếp.

## 1. Yêu cầu

- Python **>= 3.11** (đã kiểm tra trên 3.12.3)
- Linux/macOS/WSL (khuyến nghị Linux)
- Không cần GPU để chạy test/demo; training/eval dùng `tensorflow-cpu`.

## 2. Cài đặt nhanh

```bash
cd /media/tho/NEW\ DATA1/FallGuard_AI

# Cách 1: script tiện lợi
./run.sh setup

# Cách 2: thủ công
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_mediapipe_model.py
cp .env.example .env
```

Kiểm tra nhanh:

```bash
source .venv/bin/activate
python -m compileall ai backend frontend scripts tests
pytest -q          # 576 passed, 11 deselected (mặc định bỏ slow; tổng 587)
pytest -m slow -q  # 11 passed
```

## 3. Cấu hình (.env)

Copy `.env.example` thành `.env` và chỉnh các biến `FALLGUARD_*`. Không commit `.env`.

Các biến quan trọng:

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
| `FALLGUARD_MODEL_BACKEND` | `keras` | `keras` hoặc `mock` (heuristic, không phải model đã train) |
| `FALLGUARD_MODEL_PATH` | `models/fallguard_lstm.keras` | Checkpoint Keras |
| `FALLGUARD_CAMERA_SOURCE` | `0` | Webcam index, RTSP/HTTP URL, hoặc đường dẫn video |
| `FALLGUARD_ENABLE_MONITOR` | `false` | Bật camera monitor thread trong API process |
| `FALLGUARD_ENABLE_VIDEO_PREVIEW` | `false` | Camera preview opt-in, chỉ giữ trong RAM, không ghi đĩa |
| `FALLGUARD_MONITOR_QUEUE_SIZE` | `2` | Queue capture→inference; đầy thì drop frame cũ nhất |
| `FALLGUARD_CONFIDENCE_THRESHOLD` | `0.80` | Ngưỡng xác suất fall |
| `FALLGUARD_MIN_FALL_FRAMES` | `8` | Số frame liên tiếp vượt ngưỡng để xác nhận event |
| `FALLGUARD_COOLDOWN_SECONDS` | `30` | Cooldown sau event |
| `FALLGUARD_TELEGRAM_BOT_TOKEN` | rỗng | Token bot Telegram (secret, chỉ đặt trong `.env`) |
| `FALLGUARD_TELEGRAM_CHAT_ID` | rỗng | Chat ID nhận cảnh báo |
| `FALLGUARD_TELEGRAM_DRY_RUN` | `true` | `true`: chỉ render/log, không gửi thật |

## 4. Chạy nhanh

```bash
source .venv/bin/activate

# Demo offline end-to-end (không cần camera/dataset/checkpoint)
./run.sh demo

# API FastAPI
uvicorn backend.main:app --host 0.0.0.0 --port 8000
# Docs: http://localhost:8000/docs

# Dashboard Streamlit (terminal khác)
streamlit run frontend/streamlit_app.py --server.port 8501

# Hoặc chạy cả backend + dashboard
./run.sh both
```

### 4.1. Demo bằng một lệnh (backend + dashboard)

Khi cần demo với checkpoint thật nhưng không có webcam, chỉ cần:

```bash
./run.sh demo-backup
```

Lệnh này chạy **cả backend lẫn dashboard trong cùng một terminal**, dùng clip CAUCAFall
có sẵn làm nguồn camera, rồi tự mở trình duyệt khi dashboard sẵn sàng. `Ctrl-C` tắt cả hai.

Diễn biến bình thường trên CPU (đã đo):

| Thời điểm | Việc xảy ra |
|---|---|
| ~10–12 s | Backend healthy (`http://localhost:8000/health`) — lần đầu load model lâu hơn |
| ~1 s sau đó | Dashboard healthy, trình duyệt tự mở `http://localhost:8501` |
| ~20–35 s | Event ngã đầu tiên được xác nhận, hiện trong bảng và gửi Telegram (nếu bật) |
| ~40–60 s | Hết một lượt 400 frame; clip tự lặp lại sau ~5 s, demo không bị đứng hình |

Biến môi trường hữu ích (đặt trước lệnh; **env var thắng `.env`**):

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `FALLGUARD_DEMO_SOURCE` | `data/raw/benchmarks/caucafall_400f.avi` | Đổi clip demo |
| `FALLGUARD_DEMO_DB` | `data/demo.db` (xoá mỗi lần chạy) | Giữ event qua các lần chạy nếu trỏ tới file khác |
| `FALLGUARD_DEMO_NO_BROWSER` | `0` | `1` = không tự mở trình duyệt |
| `FALLGUARD_TELEGRAM_DRY_RUN` | theo `.env` | `true` = tập dượt im lặng, không gửi Telegram thật |

Ví dụ tập dượt không gửi Telegram và không mở browser:

```bash
FALLGUARD_TELEGRAM_DRY_RUN=true FALLGUARD_DEMO_NO_BROWSER=1 ./run.sh demo-backup
```

Sự cố thường gặp:

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `ERROR: port 8000 is already in use` | Instance cũ chưa tắt. `Ctrl-C` terminal đó, hoặc `ss -ltnp \| grep ':8000'` để tìm PID |
| Browser không tự mở | Không có `DISPLAY`/`xdg-open`, hoặc đặt `FALLGUARD_DEMO_NO_BROWSER=1`; mở tay `http://localhost:8501` |
| Dashboard báo OFFLINE | Backend chưa healthy; xem log ngay trên terminal, đợi đủ ~12 s |
| Skeleton đứng yên | Clip đã hết và đang mở lại (~5 s), hoặc monitor chưa nhận pose; xem `/status` → `frames_processed` |
| Không thấy event | Clip 400 frame chỉ có một đoạn ngã; đợi hết vòng lặp hoặc kiểm tra `FALLGUARD_CONFIDENCE_THRESHOLD=0.90` |

Chi tiết đầy đủ về demo dự phòng: §14.1.

## 5. API chính

| Method | Path | Mô tả |
|---|---|---|
| GET | `/health` | Liveness, không I/O |
| GET | `/status` | Trạng thái model/camera/pipeline/telegram/monitor queue |
| POST | `/predict` | Gửi landmarks `(33,4)` hoặc chấm lại buffer live |
| GET | `/events` | Danh sách event (filter/pagination) |
| GET | `/events/{id}` | Chi tiết event |
| PATCH | `/events/{id}` | Acknowledge / false_positive |
| GET | `/pose/latest` | Skeleton landmarks mới nhất, **không có video/pixels** |
| GET | `/camera/preview` | JPEG RAM-only có skeleton overlay (opt-in; `403` ở privacy mode) |

### 5.1. Camera + skeleton overlay (opt-in, RAM-only)

Muốn thấy mình trên dashboard với skeleton phủ đúng lên người:

1. Trong `.env`: `FALLGUARD_ENABLE_VIDEO_PREVIEW=true`, rồi restart backend.
2. Sidebar dashboard → **Live view** → **Camera + skeleton overlay**.
3. Tùy chọn **Mirror webcam** (lật như gương, skeleton lật cùng ảnh) và
   **Draw skeleton on camera** (tắt để canh camera, bật để kiểm tra độ khớp).

Chọn **Privacy — skeleton only** để quay lại chế độ chỉ vẽ 33 landmark. Backend chỉ giữ
đúng một frame trong RAM, ghi đè mỗi frame và xoá khi stop/close; `/camera/preview` trả
JPEG với `Cache-Control: no-store` và **không ghi file ảnh/video nào**. Nếu backend để
`FALLGUARD_ENABLE_VIDEO_PREVIEW=false`, dashboard tự hiện ghi chú privacy mode và chỉ
dùng skeleton.

## 6. Dữ liệu & training

### 6.1. Sinh dữ liệu synthetic (smoke test)

```bash
python scripts/generate_sample_data.py --clear --check-detection
python scripts/train.py --synthetic --epochs 150
python scripts/evaluate.py
```

> Kết quả synthetic chỉ để kiểm tra pipeline, **không phải benchmark thực tế**.

### 6.2. Chuyển video thật thành landmark samples (Phase 1 CLI)

Tạo manifest CSV/JSON với các cột:
`video_path,label,group_id,fall_start_frame,fall_end_frame`

- `label`: `1/fall` hoặc `0/non_fall`
- `group_id`: ID subject/recording (dùng cho group-disjoint split, **rất quan trọng**)
- `fall_start_frame/fall_end_frame`: tùy chọn, chỉ số frame decoded của đoạn té ngã

```bash
# Manifest mode
./run.sh extract --manifest data/raw/manifest.csv --output data/processed/real

# Folder mode
./run.sh extract --videos data/raw/videos --label-from-path --output data/processed/real
```

Output: `data/processed/real/<fall|non_fall>/<group_id>.npy` + `.json` sidecar.  
Script **không ghi** raw video frame/image ra đĩa.

### 6.3. Train / Evaluate trên data thật

```bash
# Train
python scripts/train.py --data data/processed/real --architecture lstm --epochs 100 --output models/fallguard_lstm.keras

# Evaluate (chỉ báo metric khi split hợp lệ; từ chối empty/single-class)
python scripts/evaluate.py --model models/fallguard_lstm.keras --data data/processed/real --output-dir reports
```

### 6.4. Dataset thật có sẵn: CAUCAFall v5 (khuyến nghị)

Đây là bộ dữ liệu **thật, có giấy phép CC BY 4.0** (DOI `10.17632/7w7fccy7ky.5`) đã được
tích hợp sẵn: 100 clip, 10 người, 19,877 frame. Toàn bộ quy trình chỉ mất ~136 MB download
(không tải 8.2 GB ảnh PNG dư thừa) và ~25 phút ingest trên CPU.

```bash
# 1) Tải clip + nhãn từ Mendeley (~136 MB, có resume)
./run.sh caucafall-download

# 2) Kiểm tra schema nhãn trước khi chạy thật (không cần MediaPipe)
./run.sh caucafall --dry-run

# 3) Ingest đầy đủ → data/processed/caucafall (chỉ ghi landmark .npy + .json)
./run.sh caucafall

# 4) Train cả hai kiến trúc (tên file riêng, KHÔNG ghi đè checkpoint mặc định)
python scripts/train.py --data data/processed/caucafall --architecture lstm \
  --epochs 60 --output models/caucafall_lstm.keras
python scripts/train.py --data data/processed/caucafall --architecture bilstm \
  --epochs 60 --output models/caucafall_bilstm.keras

# 5) Sweep threshold CHỈ trên validation, rồi báo cáo per-subject trên test
./run.sh tune --model models/caucafall_lstm.keras --data data/processed/caucafall \
  --min-recall 0.90 --output reports/caucafall_threshold_sweep.json
./run.sh caucafall-evaluate --data data/processed/caucafall \
  --model lstm=models/caucafall_lstm.keras \
  --model bilstm=models/caucafall_bilstm.keras \
  --output reports/caucafall_evaluation.json
```

Kết quả đã đo (threshold 0.80, split theo **subject**, không rò rỉ người giữa các split):

| Model | Params | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| LSTM | 56,453 | 0.9710 | 0.9643 | 0.9310 | 0.9474 |
| BiLSTM | 112,261 | 0.9839 | 0.9767 | 0.9655 | 0.9711 |

> **Đọc kèm cảnh báo này, đừng chỉ trích F1 tổng:**
> - Split test chỉ có **2 người** (s01, s07) và đều **đủ sáng**.
> - Trên subject **0 lux** ở validation (`caucafall_s06`), recall chỉ còn **0.5538 (LSTM) /
>   0.4615 (BiLSTM)** dù precision ≥ 0.94 — tức là **bỏ sót ~một nửa cú té trong bóng tối**.
>   Nguyên nhân gốc: pose detection giảm còn 74.5 % (và 57.0 % ở subject 0 lux còn lại).
> - CAUCAFall gán nhãn "người đã nằm dưới đất", **không phải** "đang té" → các metric này đo
>   trạng thái đã ngã, **không** phải thời gian phát hiện sớm.
> - Checkpoint mặc định `models/fallguard_lstm.keras` vẫn là model synthetic; model thật là
>   file riêng. Muốn dùng thật: đặt `FALLGUARD_MODEL_PATH=models/caucafall_lstm.keras`.

Chi tiết schema, bằng chứng mapping nhãn/alignment frame và toàn bộ bảng số:
[`docs/DATASET_PIPELINE.md`](docs/DATASET_PIPELINE.md).

### 6.5. Low-light enhancement (mặc định BẬT — đã đo trên clip thật)

```bash
# A/B trên 2 subject 0 lux (s06, s08) so với control đủ sáng (s01)
./run.sh lowlight-ab

# Ngưỡng thực tế phải dùng cho CAUCAFall: 85, không phải 60
python scripts/ab_low_light.py --subjects 6,8 --well-lit 1 --threshold 85 \
  --output reports/lowlight_ab_t85.json

# Control ánh sáng trung bình (s05, s09) — kiểm tra không bị hại
python scripts/ab_low_light.py --subjects 5,9 --well-lit 1 --threshold 85 \
  --output reports/lowlight_ab_midlight.json
```

Kết quả đo (2026-11-29):

| Nhóm | Số frame | Luminance TB | OFF pose rate | ON pose rate | Delta |
|---|---:|---:|---:|---:|---:|
| s06+s08 (0 lux), **clip té ngã** | 2,141 | 69.6 | 0.6025 | **0.7338** | **+13.12 pp** |
| s06+s08 (0 lux), không té | 2,124 | 69.6 | 0.7288 | 0.7505 | +2.17 pp |
| s06+s08 (0 lux), tất cả | 4,265 | 69.6 | 0.6654 | **0.7421** | **+7.67 pp** |
| s05+s09 (127–128 lux) | 4,328 | 86–89 | 0.9032 | 0.9016 | −0.16 pp |
| s01 (210 lux) | 1,644 | 101.5 | 0.9142 | 0.9142 | 0.00 pp |

Lưu ý quan trọng: clip "0 lux" của CAUCAFall có luminance trung bình **69.6/255** do camera
tự tăng gain. Vì vậy ngưỡng cũ **60 không bao giờ kích hoạt** (0 % frame được xử lý) — lần đo
đầu là no-op (66.54 % vs 66.54 %). Khi đặt ngưỡng **85**, enhancement tăng pose detection
**+13.12 pp trên đúng các clip té ngã trong tối**, +2.17 pp trên clip không té, **không đổi**
trên clip sáng và −0.16 pp (nhiễu) trên clip trung bình. Chi phí thực ~3.5 ms/frame.

→ **Mặc định hiện tại là BẬT** (`FALLGUARD_LOW_LIGHT_ENHANCEMENT=true`,
`FALLGUARD_LOW_LIGHT_THRESHOLD=85`) trong `ai/config.py` và `.env.example`. Đặt `false` để
quay lại đúng đường đi cũ. Chi tiết per-clip: `reports/lowlight_ab_t85.md`,
`reports/lowlight_ab_midlight.md`; lần đo no-op giữ ở `reports/lowlight_ab.md`.

### 6.6. Skeleton augmentation và 5-fold CV

```bash
# Train có augmentation (CHỈ training split, sau khi split theo subject)
python scripts/train.py --data data/processed/caucafall --augment \
  --epochs 60 --output models/caucafall_lstm_aug.keras

# 5-fold Leave-2-Subjects-Out: baseline LSTM vs augmented LSTM vs augmented BiLSTM
./run.sh caucafall-cv --save-models models/cv_caucafall
```

Mỗi subject được giữ làm test đúng một lần; 2 subject validation chỉ dùng để chọn threshold;
6 subject còn lại để train. Seed `20240917`, 40 epochs, **934 s** cho cả 15 lần fit trên CPU.
Kết quả ghi vào `reports/caucafall_5fold_cv.{json,md}`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| baseline LSTM | 0.9324 ± 0.0483 | 0.9346 ± 0.0541 | 0.8583 ± 0.1602 | **0.8832 ± 0.0967** | 0.9730 ± 0.0228 |
| + aug, LSTM | 0.9287 ± 0.0448 | 0.9313 ± 0.0479 | 0.8507 ± 0.1673 | 0.8755 ± 0.0980 | 0.9732 ± 0.0242 |
| + aug, BiLSTM | 0.9234 ± 0.0464 | 0.9148 ± 0.0698 | 0.8619 ± 0.1717 | 0.8718 ± 0.0960 | 0.9752 ± 0.0240 |

**Kết luận thật:** augmentation **không** tạo gain đo được (chênh lệch ≤ 0.008 F1, nhỏ hơn
nhiều so với độ lệch giữa các fold ±0.096) → mặc định vẫn **TẮT**; `--augment` vẫn dùng được
nếu có corpus lớn hơn. Fold 2 (test s08+s03, có subject 0 lux) là fold khó nhất với mọi model:
F1 ≈ 0.69–0.71, recall ≈ 0.52–0.55, precision 1.00 — đây là lý do con số trung bình là 0.88
chứ không phải 0.95 như một split may mắn.

#### CV trên corpus đã enhancement (train/serve parity)

```bash
# Cùng seed/folds/protocol với lần chạy raw, nhưng landmark từ corpus enhanced.
# Không ghi đè report/checkpoint của lần raw.
.venv/bin/python scripts/cv_caucafall.py \
  --data data/processed/caucafall_enhanced \
  --folds 5 --epochs 40 --seed 20240917 \
  --output reports/caucafall_enhanced_5fold_cv.json \
  --save-models models/cv_caucafall_enhanced
```

Fold assignment và số window giống hệt lần raw, nên chỉ biến số là landmark. Baseline LSTM:
F1 **0.8832 ± 0.0967 → 0.8990 ± 0.0812**, recall **0.8583 → 0.8854**, ROC-AUC
**0.9730 → 0.9805**, precision 0.9346 → 0.9304. Fold 2: F1 **0.7086 → 0.7391**,
recall **0.5487 → 0.6018**; riêng s08 recall **0.4921 → 0.6190**, s06 **0.7692 → 0.9846**.
Lưu ý: mỗi lần chạy tự chọn threshold trên validation của fold, nên đây là so sánh *pipeline*,
không phải ablation thuần input; ROC-AUC/PR-AUC cũng tăng nên không phải chỉ do threshold.
Report: `reports/caucafall_enhanced_5fold_cv.{json,md}`.

### 6.7. UR Fall — external test set (zero-shot)

```bash
./run.sh urfall-download     # ~85 MB, 70 clip + 2 CSV
./run.sh urfall              # ingest → data/processed/ur_fall (chỉ landmark)
./run.sh cross-dataset       # eval CAUCAFall checkpoints trên UR Fall
```

UR Fall **không bao giờ được train** và **không dùng để tune threshold**. Mỗi checkpoint
dùng threshold từ validation fold CAUCAFall của nó. Nhãn gốc UR Fall: `-1` không nằm,
`0` đang té, `1` đã nằm; policy chính là `0,1` (khớp "fallen state" của CAUCAFall), ADL luôn
là negative (kể cả các hoạt động cố tình nằm xuống). Kết quả:
`reports/urfall_external_evaluation.{json,md}`.

Kết quả đo (policy `falling+lying`, mean ± std trên 5 checkpoint):

| Model | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | Fall seq | ADL báo nhầm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline LSTM | 0.7677 ± 0.1056 | 0.3352 | 0.2887 | **0.2687 ± 0.0525** | 0.8434 | 0.6133 | 13/30 | 19/40 |
| + aug, LSTM | 0.7716 ± 0.1080 | 0.3477 | 0.2915 | 0.2830 ± 0.0666 | 0.8474 | 0.6336 | 14/30 | 19/40 |
| + aug, BiLSTM | 0.7581 ± 0.1229 | 0.3467 | 0.3465 | 0.3018 ± 0.0478 | 0.8231 | 0.6370 | 16/30 | 21/40 |

**Đây là con số phải nói thật:** in-domain F1 ≈ 0.88 rơi xuống **0.27–0.30** ngoài miền.
Precision sụp (0.93 → 0.34) vì UR Fall có các hoạt động cố tình nằm xuống. ROC-AUC của policy
`lying_only` là 0.81–0.85 → ranking chuyển miền tốt hơn operating point, tức đây là vấn đề
domain shift + định nghĩa nhãn, không phải model hỏng.

### 6.8. Promote checkpoint thật

```bash
# Train trên corpus ĐÃ bật low-light enhancement → khớp chính xác với lúc serving
./run.sh promote --data data/processed/caucafall_enhanced \
  --architecture lstm --epochs 60 --output models/caucafall_lstm_v2.keras
```

Script train trên split group-disjoint, chọn threshold **chỉ trên validation**, ghi threshold
vào `.meta.json` (`serving.threshold_source = "validation_best_f1"`), chấm test **một lần**
sau khi đã cố định threshold, rồi in ra đúng các dòng `.env` cần đặt.

Kết quả đo (2026-11-29):

| Thuộc tính | Giá trị |
|---|---|
| Kiến trúc | LSTM baseline, 56,453 params (thắng 5-fold CV) |
| Corpus | `data/processed/caucafall_enhanced` (enhancement bật) |
| Threshold | **0.90** (validation F1 0.9158, recall 0.8503) |
| Test (chấm 1 lần) | **F1 0.9647, recall 0.9425, precision 0.9880** |

```dotenv
FALLGUARD_MODEL_PATH=models/caucafall_lstm_v2.keras
FALLGUARD_MODEL_METADATA_PATH=models/caucafall_lstm_v2.meta.json
FALLGUARD_CONFIDENCE_THRESHOLD=0.90
```

### 6.9. Kiểm tra train/serve parity của enhancement

```bash
./run.sh lowlight-parity --subject caucafall_s06 --fold 1
./run.sh lowlight-parity --subject caucafall_s08 --fold 2
```

Cùng một checkpoint (subject chưa từng thấy), chấm landmark **gốc** và **đã enhance**,
threshold không đổi. Kết quả: s06 recall 0.7692 → **0.8308** (+6.15 pp),
s08 recall 0.4921 → **0.6349** (+14.29 pp). Tức là enhance không chỉ giúp pose detection mà
còn giúp chính model — lý do checkpoint promoted được train trên corpus đã enhance.

> **Lưu ý:** nếu đặt `FALLGUARD_LOW_LIGHT_ENHANCEMENT=false` thì checkpoint này bị serving
> lệch phân phối trên frame tối. Vẫn chạy được (số ở trên), nhưng kém hơn.

#### Dọn dung lượng (tùy chọn, không tự động)

Nếu bạn tải kèm `--include-frames` (thêm 8.2 GB PNG), có thể xoá phần ảnh sau khi ingest:

```bash
find data/raw/caucafall/extracted -name '*.png' | wc -l    # xem trước
find data/raw/caucafall/extracted -name '*.png' -delete    # rồi xoá
```

**Giữ lại `.avi` + `.txt`** — không thể tái tạo landmark từ `.npy` nếu đổi stride hoặc đổi
pose model.

## 7. Tuning & so sánh model (Phase 1)

### 7.1. Sweep threshold trên validation split (không đụng test split)

```bash
./run.sh tune \
  --model models/fallguard_lstm.keras \
  --data data/processed/real \
  --min-recall 0.90 \
  --output reports/threshold_sweep_real.json
```

Sau khi chọn threshold từ validation, cập nhật `FALLGUARD_CONFIDENCE_THRESHOLD` trong `.env` rồi **chỉ evaluate lại 1 lần trên test split**.

### 7.2. So sánh LSTM vs BiLSTM (cùng split xác định)

```bash
./run.sh compare --data data/processed/real --epochs 100 --output reports/model_comparison_real.json
```

Sinh ra `.json` và `.md` trong `reports/`.

## 8. Benchmark hiệu năng

```bash
# Smoke benchmark mock/synthetic
./run.sh benchmark --source synthetic --frames 120 --backend mock --output reports/benchmark_mock.json

# Benchmark trên video thật với model keras
./run.sh benchmark --source data/raw/some_real_video.mp4 --frames 300 --backend keras --output reports/benchmark_real.json
```

Báo cáo gồm FPS và latency mean/p50/p95/p99 cho các stage: pose, preprocess, inference, total.

## 9. Telegram

### 9.1. Kiểm tra gửi cảnh báo test

```bash
# Dry-run mặc định, không gọi mạng
./run.sh test-telegram

# Gửi thật (cần token/chat_id trong .env và --send)
# Khuyến nghị: FALLGUARD_TELEGRAM_DRY_RUN=false trong .env
./run.sh test-telegram --send
```

Script gửi alert có nhãn `[TEST]`, không in token/chat id.

### 9.2. Khi chạy hệ thống thật

- Đặt `FALLGUARD_TELEGRAM_BOT_TOKEN` và `FALLGUARD_TELEGRAM_CHAT_ID` trong `.env`.
- Đặt `FALLGUARD_TELEGRAM_DRY_RUN=false` khi đã sẵn sàng gửi thật.
- Kiểm tra `/status` để xem trạng thái telegram/alerts.

## 10. Live camera monitor

Monitor mặc định **tắt** (`FALLGUARD_ENABLE_MONITOR=false`).

Khi bật:

```bash
# .env
FALLGUARD_ENABLE_MONITOR=true
FALLGUARD_CAMERA_SOURCE=0          # hoặc RTSP/file path
FALLGUARD_MONITOR_QUEUE_SIZE=2     # đầy thì drop frame cũ nhất
```

Chạy API:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Kiểm tra `/status` để xem `monitor_queue_size`, `monitor_queue_depth`, `monitor_dropped_frames`.

### 10.1. API key & CORS (tùy chọn, mặc định tắt)

Mặc định `FALLGUARD_API_KEY=` rỗng → không cần auth (tiện dev/test). Khi đặt khóa, mọi
endpoint trừ `/health`, `/` và docs đều cần header `X-API-Key`:

```bash
# .env
FALLGUARD_API_KEY=mot-khoa-dai-va-ngau-nhien
FALLGUARD_CORS_ORIGINS=https://dashboard.example

# client
curl -H "X-API-Key: mot-khoa-dai-va-ngau-nhien" http://localhost:8000/events
```

`FALLGUARD_CORS_ORIGINS` nhận JSON list hoặc chuỗi phân tách bằng dấu phẩy. Khóa được
redact khỏi log. `OPTIONS` preflight được miễn auth để trình duyệt hoạt động.

### 10.2. Audit trail

Mỗi lần `PATCH /events/{id}` ghi một dòng vào `event_audit_log` (`old_status`,
`new_status`, `note`, `changed_at`) và cập nhật `updated_at`. Xem lịch sử:

```bash
curl -H "X-API-Key: $FALLGUARD_API_KEY" http://localhost:8000/events/<event_id>/audit
```

DB cũ (schema v1) được migrate tại chỗ khi khởi động; không mất event nào.

## 11. Quy tắc an toàn / bất biến

- Không ghi raw video/image ra đĩa. Dashboard chỉ hiển thị skeleton.
- Không có nhận diện khuôn mặt/định danh.
- `ai/` không import backend/HTTP/Telegram/SQLite (one-way dependency).
- Mọi tunable mới phải nằm trong `ai/config.py` với prefix `FALLGUARD_`.
- Không hardcode/log secret Telegram.
- Không bịa metric; kết quả synthetic phải được gắn nhãn SYNTHETIC.
- `FEATURE_SPEC_VERSION` và layout 145-D phải giữ ổn định trừ khi có migration có chủ đích.

## 12. Lệnh hữu ích

```bash
./run.sh setup
./run.sh demo
./run.sh demo-backup
./run.sh test
./run.sh extract --help
./run.sh caucafall-download --help
./run.sh caucafall --help
./run.sh caucafall-evaluate --help
./run.sh caucafall-cv --help
./run.sh lowlight-ab --help
./run.sh lowlight-parity --help
./run.sh urfall-download --help
./run.sh urfall --help
./run.sh cross-dataset --help
./run.sh promote --help
./run.sh tune --help
./run.sh compare --help
./run.sh benchmark --help
./run.sh test-telegram --help
```

## 13. Tài liệu liên quan

- `README.md` — tổng quan và runbook
- `PRD.md` — yêu cầu sản phẩm/engineering
- `IMPLEMENTATION_PLAN.md` — kế hoạch và assumptions
- `IMPLEMENTATION_STATUS.md` — trạng thái hoàn thành, blocked, metrics (synthetic + **CAUCAFall thật**)
- `PROJECT_CONTEXT.md` — context ngắn cho LLM/dev
- `handover-brief-context.md` — handover Phase 1 + Phase 2 (CAUCAFall)
- `docs/DATASET_PIPELINE.md` — schema CAUCAFall, bằng chứng nhãn/alignment, toàn bộ kết quả
- `docs/` — architecture, model, api, testing, deployment, privacy

## 14. Checklist demo live (làm đúng thứ tự)

Mục tiêu: chứng minh pipeline thật (webcam → pose → model → event → Telegram) mà không
ghi raw video.

> **Không có webcam / muốn demo lặp lại được?** Bỏ qua các bước dựng webcam và dùng
> §14.1 — `./run.sh demo-backup` chạy backend + dashboard bằng một lệnh. Tóm tắt nhanh
> và các biến điều khiển nằm ở §4.1.

1. **Chuẩn bị `.env`**
   ```bash
   cp .env.example .env
   # điền:
   # FALLGUARD_TELEGRAM_BOT_TOKEN=...
   # FALLGUARD_TELEGRAM_CHAT_ID=...
   # FALLGUARD_MODEL_PATH=models/caucafall_lstm_v2.keras
   # FALLGUARD_MODEL_METADATA_PATH=models/caucafall_lstm_v2.meta.json
   # FALLGUARD_MODEL_BACKEND=keras
   # FALLGUARD_CONFIDENCE_THRESHOLD=0.90     (threshold do ./run.sh promote chọn trên validation)
   # FALLGUARD_LOW_LIGHT_ENHANCEMENT=true    (mặc định; checkpoint v2 train trên corpus đã enhance)
   # FALLGUARD_LOW_LIGHT_THRESHOLD=85
   # FALLGUARD_ENABLE_MONITOR=true
   # FALLGUARD_CAMERA_SOURCE=0
   # FALLGUARD_TELEGRAM_DRY_RUN=true   (đổi false khi đã sẵn sàng gửi thật)
   # FALLGUARD_STORE_RAW_VIDEO=false   (bắt buộc)
   ```

2. **Kiểm tra Telegram ở chế độ dry-run**
   ```bash
   ./run.sh test-telegram
   ```
   Phải thấy alert `[TEST]` được render trong log, **không** gửi mạng.

3. **Gửi thật một alert test**
   ```bash
   # đặt FALLGUARD_TELEGRAM_DRY_RUN=false trong .env trước
   ./run.sh test-telegram --send
   ```
   Kiểm tra điện thoại/chat nhận được tin. Nếu fail, xem `/status` mục `alerts.failed`.

4. **Chạy backend với webcam**
   ```bash
   ./run.sh backend
   # hoặc: uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

5. **Kiểm tra health/status**
   ```bash
   curl -s http://127.0.0.1:8000/health | jq .
   curl -s http://127.0.0.1:8000/status | jq '.model.loaded, .model.backend,
     .pipeline.pose_detection_rate, .camera.monitor_enabled, .events.total'
   ```
   Kỳ vọng: `model.loaded=true`, `backend="keras"`, `monitor_enabled=true`,
   `pose_detection_rate` > 0 khi có người trong khung.

   Hiệu năng tham chiếu trên CPU 16 thread (không GPU, enhancement bật): **≈6.8 FPS**,
   tổng 146 ms/frame (pose 50 ms, preprocess 0.7 ms, inference Keras 96 ms). Chạy lại nhiều
   lần dao động 5.9–7.4 FPS tuỳ tải nền. Nếu FPS thấp hơn nhiều, kiểm tra
   `monitor_dropped_frames` và xem có process khác chiếm CPU không.

6. **Xem skeleton (không video)**
   ```bash
   ./run.sh dashboard
   # mở http://localhost:8501
   # hoặc dùng ./run.sh demo-backup để backend + dashboard tự chạy và tự mở browser
   ```
   Dashboard chỉ vẽ 33 landmark; không có ảnh/video. Khung skeleton cập nhật trong
   trình duyệt ở ~10 Hz và tự phóng to (auto-fit); các ô số liệu refresh mỗi 1 s.
   HUD của khung skeleton ghi rõ nguồn: `webcam 0` hay `video file: caucafall_400f.avi`.

7. **Kích hoạt một event** (người thật nằm xuống trong khung, hoặc dùng buffer)
   ```bash
   curl -s http://127.0.0.1:8000/events | jq '.total, .events[0]'
   ```
   Nếu có event: `PATCH` để acknowledge và xem audit:
   ```bash
   curl -X PATCH http://127.0.0.1:8000/events/<id> \
     -H 'Content-Type: application/json' \
     -d '{"status":"acknowledged","note":"demo"}'
   curl -s http://127.0.0.1:8000/events/<id>/audit | jq .
   ```

8. **Nếu bật API key** (`FALLGUARD_API_KEY` khác rỗng), thêm header vào mọi lệnh trừ
   `/health`:
   ```bash
   curl -H "X-API-Key: $FALLGUARD_API_KEY" http://127.0.0.1:8000/events
   ```

9. **Dừng và kiểm tra privacy**
   ```bash
   # Ctrl-C backend
   ls data/*.mp4 data/*.avi 2>/dev/null || echo "no raw video stored (correct)"
   ```

**Lưu ý:** đây là prototype, không phải thiết bị y tế. Mọi alert cần người xác minh.

### 14.1. Phương án B — demo dự phòng bằng video (không cần webcam)

Dùng khi hội trường không có webcam, webcam lỗi, hoặc cần một buổi demo lặp lại được
(repeatable) với đúng checkpoint đã promote. Lệnh này chạy **backend thật + dashboard thật**
với monitor bật, nhưng nguồn camera là clip CAUCAFall có sẵn. Tóm tắt một lệnh, timeline
và các biến điều khiển: §4.1.

```bash
./run.sh demo-backup
```

Nó tự export (biến môi trường thắng `.env`):

| Biến | Giá trị |
|---|---|
| `FALLGUARD_MODEL_BACKEND` | `keras` |
| `FALLGUARD_MODEL_PATH` | `models/caucafall_lstm_v2.keras` |
| `FALLGUARD_MODEL_METADATA_PATH` | `models/caucafall_lstm_v2.meta.json` |
| `FALLGUARD_CONFIDENCE_THRESHOLD` | `0.90` (chọn trên validation, không phải test) |
| `FALLGUARD_LOW_LIGHT_ENHANCEMENT` / `_THRESHOLD` | `true` / `85` |
| `FALLGUARD_ENABLE_MONITOR` | `true` |
| `FALLGUARD_CAMERA_SOURCE` | `data/raw/benchmarks/caucafall_400f.avi` |
| `FALLGUARD_STORE_RAW_VIDEO` | `false` |

Telegram vẫn đọc từ `.env`: nếu chưa có token/chat id thì `FALLGUARD_TELEGRAM_DRY_RUN=true`
(alert được render trong log, không gửi mạng). Muốn gửi thật thì set token/chat id và
`FALLGUARD_TELEGRAM_DRY_RUN=false` trong `.env` trước khi chạy.

Đổi clip khác mà không sửa `run.sh`:

```bash
FALLGUARD_DEMO_SOURCE=/duong/dan/clip.mp4 ./run.sh demo-backup
```

Hành vi cần biết:

- Đây là **một lệnh duy nhất** cho buổi bảo vệ: nó chạy backend + dashboard trong cùng
  terminal, tự mở `http://localhost:8501` khi dashboard sẵn sàng (tắt bằng
  `FALLGUARD_DEMO_NO_BROWSER=1`), và `Ctrl-C` tắt cả hai.
- Nếu cổng 8000/8501 đang bị chiếm, lệnh **dừng ngay trước khi xoá DB** và in PID/port
  đang giữ cổng, nên chạy hai instance không làm mất event của instance đang chạy.
- Mỗi lần chạy dùng `data/demo.db` mới (không đụng `data/fallguard.db`); đặt
  `FALLGUARD_DEMO_DB=/path/demo.db` nếu muốn giữ event qua các lần chạy.
- Dashboard cập nhật số liệu mỗi 1 s; skeleton được vẽ trong trình duyệt ở ~10 Hz và tự
  phóng to (auto-fit) để nhìn rõ trên máy chiếu. HUD ghi `video file: caucafall_400f.avi`,
  khác với `webcam 0` của chế độ camera thật — nhìn HUD là biết đang demo nguồn nào.
- Clip được replay đúng FPS gốc (monitor có pacing), và **tự lặp lại** sau khi hết clip
  (nguồn camera mở lại sau ~5 s), nên buổi demo không bị "đứng hình".
- Ở ~7 FPS inference, một lượt 400 frame mất khoảng 1 phút; monitor bỏ frame cũ khi lag
  (`monitor_dropped_frames` trong `/status`), đúng thiết kế chống tăng latency.
- Kiểm tra đã có event:
  ```bash
  curl -s http://127.0.0.1:8000/events | jq '.total, .events[0]'
  ```
  Nếu có, PATCH acknowledge + xem audit như bước 7 ở trên.
- Privacy: không có frame nào được ghi ra đĩa; kiểm tra bằng
  `find data -name '*.mp4' -o -name '*.avi'` (chỉ thấy clip benchmark/raw có sẵn).

Nếu checkpoint/clip chưa tồn tại, lệnh dừng ngay với thông báo đường dẫn còn thiếu — không
chạy với model mock mà không nói rõ.
