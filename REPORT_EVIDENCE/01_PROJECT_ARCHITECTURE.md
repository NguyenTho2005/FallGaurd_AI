# Kiến trúc FallGuard AI

Thời điểm kiểm kê: 2026-12-17 (máy local). **Đã xác minh** nghĩa là đã đọc mã/tệp hiện có hoặc chạy kiểm tra được ghi rõ; **lịch sử** là kết quả do lần chạy trước lưu lại; **chưa kiểm chứng** là chưa chạy lại trong đợt kiểm kê này. Các liên kết dưới đây trỏ tới bằng chứng trong repository.

## Luồng xử lý hiện hành

`Camera/video → (tăng sáng tùy ngưỡng) → MediaPipe PoseLandmarker → 33 landmarks → chuẩn hóa → 145 đặc trưng/frame → cửa sổ 30 frame → Keras LSTM → xác nhận 8 cửa sổ liên tiếp → SQLite → Telegram → FastAPI/Streamlit`.

Luồng trên được đối chiếu từ [cấu hình](../ai/config.py), [pipeline](../ai/inference/pipeline.py), [dịch vụ](../backend/services/inference_service.py), [API](../backend/api/routes.py) và [dashboard](../frontend/streamlit_app.py). Cửa sổ quá 50% frame thiếu pose không sẵn sàng để chấm điểm ([sequence_buffer.py](../ai/inference/sequence_buffer.py)). Sau một sự kiện có cooldown 30 giây ([fall_detector.py](../ai/inference/fall_detector.py)). Dịch vụ ghi sự kiện trước khi gửi cảnh báo ([inference_service.py](../backend/services/inference_service.py)).

## Thành phần

| Thành phần | Vai trò | Bằng chứng |
|---|---|---|
| `ai/pose` | Nguồn ảnh, MediaPipe, tăng sáng LAB-CLAHE/gamma | [pose_estimator.py](../ai/pose/pose_estimator.py), [low_light.py](../ai/pose/low_light.py) |
| `ai/preprocessing` | Chuẩn hóa landmarks, vector đặc trưng | [pose_normalizer.py](../ai/preprocessing/pose_normalizer.py), [pose_preprocessor.py](../ai/preprocessing/pose_preprocessor.py) |
| `ai/models`, `ai/inference` | Load checkpoint, chấm điểm, trạng thái sự kiện | [predictor.py](../ai/models/predictor.py), [pipeline.py](../ai/inference/pipeline.py) |
| `backend` | FastAPI, SQLite, gửi Telegram, camera monitor | [main.py](../backend/main.py), [repository.py](../backend/database/repository.py) |
| `frontend` | Streamlit, hình skeleton và tùy chọn preview | [streamlit_app.py](../frontend/streamlit_app.py) |
| `scripts`, `tests` | Chuẩn bị dữ liệu, huấn luyện, đánh giá, kiểm thử | [run.sh](../run.sh), [pytest.ini](../pytest.ini) |

## Cấu hình local (đã xác minh từ `.env`, không trích bí mật)

Backend `keras`, checkpoint `models/caucafall_lstm_v2.keras` cùng sidecar, cửa sổ 30, ngưỡng xác suất 0,90, 8 cửa sổ xác nhận, cooldown 30 giây. Camera source `0`, monitor và preview đang bật; tăng sáng bật với ngưỡng 85/255; `store_raw_video=false`. CORS cho phép `*`; API key hiện **chưa cấu hình**, nên middleware xác thực không bật. Telegram có đủ cấu hình để thử gửi thật (`enabled=true`, `dry_run=false`); **chưa thử gửi** và không khẳng định việc gửi thành công. Mã có thể trả ảnh JPEG preview trong RAM và gửi ảnh xác nhận qua Telegram, nên mô tả "chỉ skeleton" không đúng cho mọi luồng. [`.env`](../.env), [config.py](../ai/config.py), [routes.py](../backend/api/routes.py), [telegram.py](../backend/alerts/telegram.py).

## Giới hạn kiến trúc

SQLite là lưu trữ local; chưa thấy cơ chế điều phối nhiều camera hay dự phòng kênh cảnh báo trong mã đã đọc. API key chỉ được kiểm tra khi cấu hình có giá trị; `/health`, `/`, docs và OPTIONS được miễn ([main.py](../backend/main.py)). Thông lượng CPU và kết quả ML là số lịch sử, xem [04_EXPERIMENTAL_RESULTS.md](04_EXPERIMENTAL_RESULTS.md). Chưa chạy monitor với webcam thật trong đợt này.
