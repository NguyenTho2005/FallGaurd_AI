# USE.md — Hướng dẫn sử dụng FallGuard AI

> **Cảnh báo quan trọng:** FallGuard AI là **prototype** phát hiện *khả năng* té ngã từ dữ liệu pose camera. Đây **không phải thiết bị y tế**, không chẩn đoán, không thay thế dịch vụ cấp cứu hay giám sát của con người. Mọi cảnh báo đều cần con người kiểm tra trực tiếp.

## 1. Cài đặt & chạy nhanh

Yêu cầu: Python >= 3.11 (đã kiểm trên 3.12) trên Linux/macOS/WSL, `git`, không cần GPU.

### 1.1. Clone trên máy mới

> **Repo không chứa dataset, landmark, checkpoint hay `.env`.** Nó chỉ chứa code, docs,
> script tải/xử lý dữ liệu và số liệu đã đo trong `reports/`. Clone xong phải chạy setup;
> muốn có model thật thì phục hồi từ backup hoặc dựng lại từ dataset.

```bash
git clone https://github.com/NguyenTho2005/FallGaurd_AI.git
cd FallGaurd_AI

# 1. Bắt buộc sau khi clone: git không giữ bit thực thi của run.sh
chmod +x run.sh

# 2. Tạo virtualenv TRƯỚC — ./run.sh setup dừng ngay nếu chưa có .venv
python3 -m venv .venv

# 3. Cài deps + tải MediaPipe pose asset + tạo .env từ .env.example
./run.sh setup
```

Hai cái bẫy của bản clone sạch, cả hai đã kiểm tra trên repo này:

- `./run.sh` → `Permission denied`: file được commit với mode `100644`, nên clone ra không
  có bit `x`. `chmod +x run.sh` một lần, hoặc gọi `bash run.sh …`.
- `./run.sh setup` → `ERROR: virtualenv not found`: `run.sh` không tự tạo venv, phải
  `python3 -m venv .venv` trước.

`./run.sh setup` làm đúng ba việc: `pip install -r requirements.txt`,
`scripts/download_mediapipe_model.py` (tải `pose_landmarker_lite.task`, không nằm trong git),
và copy `.env.example` → `.env` nếu `.env` chưa có.

Sau bước này là chạy được ngay những gì **không** cần artefact thật:

```bash
./run.sh demo        # pipeline offline trên dữ liệu synthetic
./run.sh test        # 576 passed, 11 deselected; thêm -m slow để chạy cả phần chậm
```

Test suite không cần checkpoint thật: nó dùng `FALLGUARD_MODEL_BACKEND=mock` và tự dựng
model Keras nhỏ trong process.

### 1.2. Artefact nào có trên Git, cái nào không

| Artefact | Trong repo? | Cách có lại |
|---|---|---|
| code, `docs/`, `reports/`, `scripts/` | ✅ | `git clone` |
| `.env` (chứa token Telegram) | ❌ git-ignore | `./run.sh setup` tạo từ `.env.example`; điền `FALLGUARD_TELEGRAM_BOT_TOKEN` / `CHAT_ID` |
| `ai/pose/mediapipe_models/pose_landmarker_lite.task` | ❌ | `./run.sh setup` |
| `models/*.keras` + `*.meta.json` | ❌ | chép từ backup, hoặc `./run.sh promote` (mục 1.3) |
| `data/raw/caucafall` (152 MB) | ❌ | `./run.sh caucafall-download` |
| `data/raw/ur_fall` (94 MB) | ❌ | `./run.sh urfall-download` |
| `data/processed/` landmark (~18 MB) | ❌ | `./run.sh caucafall` / `./run.sh urfall` (sinh lại từ raw) |
| `data/raw/benchmarks/caucafall_400f.avi` (28 MB) | ❌ | script rebuild trong `docs/DATASET_PIPELINE.md` §12 |
| `data/*.db` | ❌ | backend tự tạo khi chạy |

`demo-backup` cần đúng **ba** artefact: checkpoint + sidecar `.meta.json` + clip benchmark.
Thiếu cái nào lệnh dừng và in đường dẫn còn thiếu, không âm thầm chuyển sang mock.

### 1.3. Lấy lại checkpoint: backup hay dựng lại

**Đường A — phục hồi từ backup (~2 phút).** Trước khi xoá thư mục cũ, đóng gói:

```bash
tar czf fallguard-artefacts.tar.gz \
  .env \
  models/caucafall_lstm_v2.keras models/caucafall_lstm_v2.meta.json \
  data/raw/benchmarks/caucafall_400f.avi
```

Máy mới, trong thư mục repo vừa clone:

```bash
tar xzf fallguard-artefacts.tar.gz
./run.sh demo-backup
```

`.env` phải trỏ đúng checkpoint (`FALLGUARD_MODEL_PATH`) và threshold `0.90` như mục 2.
File `.meta.json` là **hợp đồng serving** — phải đi cùng `.keras`, thiếu nó model vẫn load
nhưng mất kiểm tra feature-spec/threshold.

**Đường B — dựng lại từ dataset (~1 giờ CPU).**

```bash
./run.sh caucafall-download                      # ~136 MB: .avi + .txt
./run.sh caucafall                               # → data/processed/caucafall (~25 phút)
./run.sh promote --architecture lstm --epochs 60 # → models/caucafall_lstm_v2.keras + .meta.json
```

Threshold được chọn lại trên validation trong lần train này, nên **không chắc ra đúng 0.90**
— mở `models/caucafall_lstm_v2.meta.json`, đọc `serving.confidence_threshold` rồi cập nhật
`FALLGUARD_CONFIDENCE_THRESHOLD` trong `.env`. Muốn clip backup: chạy snippet
trong `docs/DATASET_PIPELINE.md` §12 để ghép 2 clip CAUCAFall thành
`data/raw/benchmarks/caucafall_400f.avi`.

Bộ external test (UR Fall), chỉ cần khi muốn tái lập số zero-shot:

```bash
./run.sh urfall-download && ./run.sh urfall && ./run.sh cross-dataset
```

### 1.4. Chạy

```bash
# Chạy báo cáo: webcam thật + dashboard + Telegram theo .env
./run.sh both
```

| Lệnh | Dùng khi nào |
|---|---|
| `./run.sh both` | **Chế độ báo cáo**: backend + dashboard, nguồn webcam trong `.env` |
| `./run.sh demo-backup` | Không có webcam / cần clip lặp lại được |
| `./run.sh backend` | Chỉ chạy API |
| `./run.sh dashboard` | Chỉ chạy dashboard (backend phải đang chạy) |
| `./run.sh test` | Chạy test suite |
| `./run.sh test-telegram` | Kiểm tra Telegram (mặc định dry-run) |

`./run.sh both` kiểm tra cổng 8000/8501 trước khi chạy, đợi backend healthy (~10–12 s), tự mở `http://localhost:8501` nếu có trình duyệt, và `Ctrl-C` tắt cả hai.

## 2. Cấu hình `.env`

`.env` được git-ignore, không commit. Biến môi trường đặt trước lệnh sẽ **thắng** giá trị trong `.env`.

Cấu hình đang dùng cho báo cáo:

| Biến | Giá trị | Ý nghĩa |
|---|---|---|
| `FALLGUARD_MODEL_BACKEND` | `keras` | Dùng checkpoint thật, không phải mock |
| `FALLGUARD_MODEL_PATH` | `models/caucafall_lstm_v2.keras` | Checkpoint đã promote |
| `FALLGUARD_MODEL_METADATA_PATH` | `models/caucafall_lstm_v2.meta.json` | Threshold/feature spec đi kèm |
| `FALLGUARD_CONFIDENCE_THRESHOLD` | `0.90` | Ngưỡng fall đã chọn trên validation |
| `FALLGUARD_MIN_FALL_FRAMES` | `8` | Số frame liên tiếp vượt ngưỡng để xác nhận event |
| `FALLGUARD_COOLDOWN_SECONDS` | `30` | Không lặp cảnh báo trong 30 s |
| `FALLGUARD_LOW_LIGHT_ENHANCEMENT` | `true` | Bật tăng sáng cho frame tối |
| `FALLGUARD_LOW_LIGHT_THRESHOLD` | `85` | Ngưỡng luminance đã đo trên CAUCAFall |
| `FALLGUARD_CAMERA_SOURCE` | `0` | Webcam mặc định |
| `FALLGUARD_ENABLE_MONITOR` | `true` | Chạy camera monitor trong API process |
| `FALLGUARD_ENABLE_VIDEO_PREVIEW` | `true` | Cho phép preview RAM-only trên dashboard |
| `FALLGUARD_STORE_RAW_VIDEO` | `false` | **Bắt buộc false** — không ghi raw video |
| `FALLGUARD_TELEGRAM_ENABLED` | `true` | Gửi cảnh báo Telegram |
| `FALLGUARD_TELEGRAM_DRY_RUN` | `false` | `false` = gửi thật; `true` = chỉ log |
| `FALLGUARD_API_PORT` | `8000` | Cổng backend |
| `FALLGUARD_DB_PATH` | `data/fallguard.db` | SQLite event store |

Token/chat ID Telegram chỉ nằm trong `.env`; không in ra log hay tài liệu.

## 3. Các chế độ chạy

### 3.1. Báo cáo với webcam — `./run.sh both`

```bash
./run.sh both
```

- Đọc toàn bộ cấu hình từ `.env`: webcam `0`, monitor bật, preview bật, model v2, Telegram thật.
- Backend: `http://localhost:8000`; API docs: `http://localhost:8000/docs`.
- Dashboard: `http://localhost:8501`.
- Muốn tập dượt im lặng, không gửi Telegram:

```bash
FALLGUARD_TELEGRAM_DRY_RUN=true ./run.sh both
```

### 3.2. Chạy riêng backend / dashboard

```bash
# Terminal 1
./run.sh backend

# Terminal 2
./run.sh dashboard
```

Chỉ dùng khi cần debug riêng; buổi báo cáo nên dùng `./run.sh both` để một `Ctrl-C` tắt sạch.

### 3.3. Dự phòng bằng clip — `./run.sh demo-backup`

Dùng khi hội trường không có webcam, webcam lỗi, hoặc cần demo lặp lại được:

```bash
./run.sh demo-backup
```

Lệnh này chạy backend + dashboard với checkpoint v2 và clip
`data/raw/benchmarks/caucafall_400f.avi` làm nguồn camera. Nó **không sửa `.env`**, chỉ
export biến trong process của chính nó.

| Đặc điểm | Giá trị |
|---|---|
| Event store | `data/demo.db` mới mỗi lần chạy (không đụng `data/fallguard.db`) |
| Clip | Replay đúng FPS gốc, tự lặp lại sau ~5 s khi hết |
| Event đầu tiên | Thường sau ~20–35 s |
| Telegram | Vẫn đọc từ `.env` |
| Đổi clip | `FALLGUARD_DEMO_SOURCE=/path/clip.mp4 ./run.sh demo-backup` |
| Không tự mở browser | `FALLGUARD_DEMO_NO_BROWSER=1 ./run.sh demo-backup` |
| Giữ event giữa các lần chạy | `FALLGUARD_DEMO_DB=/path/demo.db ./run.sh demo-backup` |

Nếu checkpoint hoặc clip thiếu, lệnh dừng ngay và in đường dẫn còn thiếu — không âm thầm chạy model mock.

### 3.4. Dừng hệ thống

- Terminal đang chạy: `Ctrl-C`.
- Nếu chạy nền/detached:

```bash
pkill -f "[b]ash ./run.sh both"
```

Kiểm tra cổng đã trống:

```bash
ss -ltn | grep -E ':8000|:8501' || echo "8000/8501 free"
```

## 4. Dashboard

### 4.1. Live view — camera hoặc privacy

Sidebar → **Live view**:

| Chế độ | Hiển thị |
|---|---|
| **Camera + skeleton overlay** | Ảnh webcam + 33 landmark vẽ đè, cập nhật ~10 Hz |
| **Privacy — skeleton only** | Chỉ skeleton trên nền tối, không có pixel camera |

Khi backend bật `FALLGUARD_ENABLE_VIDEO_PREVIEW=true`, dashboard mặc định chọn camera
overlay. Nếu backend để `false`, mục camera bị khoá và dashboard chỉ vẽ skeleton.

Tùy chọn khi ở chế độ camera:

- **Mirror webcam**: lật ảnh như gương; landmark lật cùng ảnh nên vẫn khớp.
- **Draw skeleton on camera**: tắt để canh khung hình, bật để kiểm tra độ khớp.

Skeleton được vẽ **trực tiếp lên đúng frame** pipeline vừa xử lý rồi mới encode JPEG,
nên ảnh và skeleton không lệch frame. Mỗi lần chỉ giữ **một frame trong RAM**, ghi đè
frame cũ; không ghi ảnh/video ra đĩa.

### 4.2. Canh camera

- Chỉ số webcam `0` hoạt động trên máy này (640×480). Đóng Cheese/Meet/Zoom trước khi chạy.
- Đặt camera cách người **1–1.5 m**, thấy từ đầu đến hông.
- Nếu camera quá gần, landmark dồn lên mặt/vai và `p(fall)` có thể tăng tạm thời (đã thấy
  ~0.6 khi chỉ thấy mặt). Đây là lỗi khung hình, không phải lỗi overlay; lùi camera ra.
- Đợi ~10–15 s sau khi mở để buffer đầy trước khi bắt đầu nói.

### 4.3. Nguồn camera trên HUD

HUD/caption ghi rõ nguồn:

- `camera_01 · webcam 0` khi dùng webcam thật.
- `camera_01 · video file: caucafall_400f.avi` khi dùng `demo-backup`.

Nhìn HUD là biết đang demo nguồn nào, không cần đoán.

## 5. Telegram

```bash
# Dry-run: render alert trong log, không gửi mạng
./run.sh test-telegram

# Gửi thật (cần token/chat ID trong .env)
./run.sh test-telegram --send
```

- `.env` hiện đặt `FALLGUARD_TELEGRAM_DRY_RUN=false` → `./run.sh both` gửi cảnh báo thật.
- `FALLGUARD_TELEGRAM_SEND_PHOTO=true` (mặc định) gửi frame xác nhận té ngã
  dưới dạng ảnh JPEG kèm nội dung cảnh báo. Ảnh chỉ gửi khi sự kiện đến từ camera;
  sự kiện từ landmark API vẫn gửi tin chữ. Đặt `false` để chỉ gửi chữ.
- Ảnh không lưu trên máy hoặc trong SQLite, nhưng được tải lên và lưu theo chính sách
  của Telegram. Nếu gửi ảnh lỗi, hệ thống thử gửi cảnh báo chữ và ghi lý do vào event.
- Không in token/chat ID ra terminal hay log.
- Kiểm tra trạng thái: `GET /status` → `telegram` và `alerts`.
- Nếu alert fail, event vẫn được lưu với `status=detected` và lý do trong `note`.

## 6. API

### 6.1. Endpoint chính

| Method | Path | Mô tả |
|---|---|---|
| GET | `/health` | Liveness, không I/O |
| GET | `/status` | Model, camera, pipeline, Telegram, event counter |
| POST | `/predict` | Chấm landmark `(33,4)` hoặc buffer live |
| GET | `/events` | Danh sách event, filter/pagination |
| GET | `/events/{id}` | Chi tiết event |
| PATCH | `/events/{id}` | Acknowledge hoặc false_positive |
| GET | `/events/{id}/audit` | Lịch sử đổi trạng thái |
| GET | `/pose/latest` | 33 landmark, **không có pixel** |
| GET | `/camera/preview` | JPEG RAM-only + skeleton overlay (opt-in) |

### 6.2. Kiểm tra nhanh

```bash
curl -s http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/status | jq '
  .model.loaded, .model.backend, .camera.source_label,
  .camera.monitor_enabled, .camera.video_preview_enabled,
  .pipeline.pose_detection_rate, .events.total'

curl -s http://127.0.0.1:8000/events | jq '.total, .events[0]'

# Acknowledge event mới nhất
curl -X PATCH http://127.0.0.1:8000/events/<event_id> \
  -H 'Content-Type: application/json' \
  -d '{"status":"acknowledged","note":"demo"}'
```

Kỳ vọng khi webcam hoạt động: `model.loaded=true`, `backend="keras"`,
`source_label="webcam 0"`, `monitor_enabled=true`,
`video_preview_enabled=true`, `pose_detection_rate > 0`.

### 6.3. API key (tùy chọn)

Hiện `FALLGUARD_API_KEY` để trống nên không cần auth. Nếu đặt khóa, mọi endpoint trừ
`/health`, `/` và docs cần header:

```bash
curl -H "X-API-Key: $FALLGUARD_API_KEY" http://127.0.0.1:8000/events
```

`/camera/preview` cũng yêu cầu khóa khi bật auth; dashboard đọc khóa từ `settings.api_key`.

## 7. Checklist báo cáo

### 7.1. Thông số model đang dùng

| Thuộc tính | Giá trị |
|---|---|
| Checkpoint | `models/caucafall_lstm_v2.keras` (LSTM, 56,453 params) |
| Threshold serving | `0.90` (chọn trên validation) |
| Test CAUCAFall (chấm một lần) | F1 **0.9647**, recall 0.9425, precision 0.9880 |
| 5-fold leave-2-subjects-out | F1 **0.8832 ± 0.0967** (baseline LSTM) |
| UR Fall zero-shot | F1 **0.27–0.30** (domain shift; không dùng để tune) |

Lưu ý khi báo cáo: CAUCAFall gán nhãn **trạng thái đã nằm dưới đất**, không phải thời
điểm bắt đầu té, nên metric đo trạng thái đã ngã chứ không phải thời gian phát hiện sớm.
UR Fall thấp hơn nhiều vì khác phòng, khác camera và có hoạt động cố tình nằm xuống.

### 7.2. Trình tự demo

1. Kiểm tra `.env`: `MODEL_PATH` v2, threshold `0.90`, `STORE_RAW_VIDEO=false`,
   `ENABLE_MONITOR=true`, `ENABLE_VIDEO_PREVIEW=true`, Telegram đúng chế độ.
2. (Tùy chọn) `./run.sh test-telegram` để xác nhận dry-run; `--send` nếu muốn thử thật.
3. Chạy `./run.sh both`, đợi backend healthy (~10–12 s).
4. Mở/refresh `http://localhost:8501`; sidebar chọn **Camera + skeleton overlay**.
5. Kiểm tra caption `webcam 0`, `Poses` > 0, model `keras`, không có event lạ.
6. Ngồi/đứng bình thường → `NORMAL`, p(fall) thấp.
7. Nằm xuống trong khung (thấy đủ thân người) → sau ~8 frame vượt ngưỡng, event `FALL`
   xuất hiện trong bảng và Telegram gửi (nếu bật).
8. Acknowledge event để minh hoạ audit trail.
9. Chuyển **Privacy — skeleton only** để chứng minh chế độ không camera.
10. `Ctrl-C`, kiểm tra cổng trống và không có file ảnh/video mới trong `data/`.

### 7.3. Phương án dự phòng

Nếu webcam không mở được ngay trước giờ báo cáo:

```bash
./run.sh demo-backup
```

Không cần sửa `.env`; clip tự lặp, dashboard tự mở, event đầu tiên sau ~20–35 s.

## 8. Sự cố thường gặp

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `ERROR: virtualenv not found at …/.venv` | Máy mới clone chưa có venv. `python3 -m venv .venv` rồi `./run.sh setup` — `run.sh` không tự tạo venv |
| `./run.sh: Permission denied` | Clone không giữ bit thực thi: `chmod +x run.sh`, hoặc dùng `bash run.sh …` |
| `ERROR: MediaPipe pose asset missing` | Chưa chạy `./run.sh setup` (file `.task` không nằm trong git) |
| `ERROR: promoted checkpoint not found` | Chưa có `models/caucafall_lstm_v2.keras` + `.meta.json`: phục hồi từ backup hoặc `./run.sh promote` (mục 1.3) |
| `ERROR: backup clip not found` | Thiếu `data/raw/benchmarks/caucafall_400f.avi`; rebuild theo `docs/DATASET_PIPELINE.md` §12 hoặc `FALLGUARD_DEMO_SOURCE=/path/clip.avi` |
| `port 8000 is already in use` | Instance cũ chưa tắt. `Ctrl-C` terminal đó hoặc `pkill -f "[b]ash ./run.sh both"`; kiểm tra `ss -ltnp \| grep ':8000'` |
| Browser không tự mở | Không có `DISPLAY`/`xdg-open`; mở tay `http://localhost:8501` hoặc đặt `FALLGUARD_DEMO_NO_BROWSER=1` |
| Dashboard báo OFFLINE | Backend chưa healthy; xem log terminal, đợi đủ ~12 s |
| Camera `DISCONNECTED` | App khác đang giữ webcam; đóng Cheese/Meet/Zoom, kiểm tra `ls /dev/video*`, dùng `CAMERA_SOURCE=0` |
| Skeleton chỉ dính mặt/vai | Camera quá gần; lùi ra 1–1.5 m để thấy đầu → hông |
| `p(fall)` cao nhưng không có event | Chưa đủ 8 frame liên tiếp hoặc chưa đạt 0.90; đợi buffer đầy, giữ đủ người trong khung |
| Không thấy event khi `demo-backup` | Clip chỉ có một đoạn ngã mỗi vòng; đợi 20–35 s hoặc hết vòng lặp |
| Telegram không nhận | Kiểm tra `/status` → `telegram`, `alerts`; chạy `./run.sh test-telegram --send`; xác nhận `DRY_RUN=false` |
| Skeleton đứng yên sau khi tắt backend | Tab dashboard giữ frame cuối; refresh trang |

## 9. Privacy & bất biến

- `FALLGUARD_STORE_RAW_VIDEO=false`: **không ghi raw frame/video ra đĩa**.
- Preview camera là opt-in: chỉ giữ **một frame trong RAM**, ghi đè mỗi frame, xoá khi
  stop/close; `/camera/preview` trả `Cache-Control: no-store`; không ghi file.
- `/pose/latest` chỉ trả landmark, không bao giờ trả pixel/ảnh.
- Không nhận diện khuôn mặt/định danh.
- `ai/` không import `backend/`, HTTP, Telegram hay SQLite (one-way dependency).
- Mọi tunable mới nằm trong `ai/config.py` với prefix `FALLGUARD_`.
- Không hardcode/in token hay API key trong code, log, tài liệu.
- Không bịa metric; kết quả synthetic phải gắn nhãn **SYNTHETIC**.

Kiểm tra nhanh sau buổi demo:

```bash
find data -type f \( -name '*.jpg' -o -name '*.jpeg' -o -name '*.png' \
  -o -name '*.avi' -o -name '*.mp4' \) -newermt '-2 hours'
# Chỉ được thấy clip benchmark có sẵn, không có file preview mới.
```

## 10. Tài liệu & lệnh nâng cao

Các phần training, dataset, CV, low-light A/B và benchmark đã được rút khỏi tài liệu
sử dụng này. Kết quả và cách tái lập nằm ở:

- `README.md` — tổng quan, kết quả model, bảng biến môi trường đầy đủ.
- `docs/DATASET_PIPELINE.md` — CAUCAFall, low-light, 5-fold CV, UR Fall, cách tái lập.
- `docs/api.md` — chi tiết request/response của API.
- `docs/architecture.md` — kiến trúc và luồng dữ liệu.
- `docs/privacy.md` — cơ chế đảm bảo privacy.
- `docs/testing.md` — test suite và count.

Các lệnh nâng cao vẫn còn trong `run.sh` (xem `./run.sh` không tham số):

```bash
./run.sh caucafall-download # tải CAUCAFall v5 (.avi + .txt, ~136 MB)
./run.sh train              # train synthetic
./run.sh promote            # train + promote checkpoint CAUCAFall
./run.sh caucafall          # ingest CAUCAFall
./run.sh caucafall-cv       # 5-fold CV
./run.sh lowlight-ab        # A/B low-light
./run.sh urfall             # ingest UR Fall
./run.sh cross-dataset      # zero-shot CAUCAFall → UR Fall
./run.sh benchmark          # đo FPS/latency
```
