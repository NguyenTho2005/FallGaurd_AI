# FallGuard AI — Project context

> Cập nhật: 2026-12-16. Đây là bản tổng quan để bắt đầu đọc dự án. Khi triển khai hoặc trích dẫn số liệu, kiểm tra lại mã nguồn, cấu hình và báo cáo đánh giá.

## Mục tiêu

FallGuard AI là prototype phát hiện **khả năng té ngã** từ một camera RGB. Hệ thống trích xuất pose người, phân loại chuỗi chuyển động, xác nhận sự kiện qua nhiều cửa sổ liên tiếp, lưu metadata vào SQLite và có thể gửi cảnh báo Telegram. Dashboard Streamlit hiển thị trạng thái, skeleton, lịch sử và cho phép xác nhận cảnh báo.

**Không phải thiết bị y tế.** Kết quả không chẩn đoán sức khỏe, không thay thế cấp cứu hoặc giám sát của con người. Mọi cảnh báo cần được kiểm tra trực tiếp.

## Kiến trúc và luồng xử lý

```text
Webcam / RTSP / HTTP stream / video file
  → OpenCV frame (tùy chọn tăng sáng khi tối)
  → MediaPipe PoseLandmarker: 33 landmarks
  → chuẩn hóa pose → vector 145 đặc trưng
  → bộ đệm trượt 30 frame, giữ cả frame mất pose
  → Keras LSTM/BiLSTM hoặc mock → xác suất fall
  → ngưỡng + số cửa sổ liên tiếp + cooldown → FallEvent
  → lưu SQLite trước, thử gửi Telegram sau
  → FastAPI → dashboard Streamlit
```

| Thư mục | Trách nhiệm |
|---|---|
| `ai/` | Pose, tiền xử lý, model, suy luận, huấn luyện, đánh giá; không phụ thuộc HTTP, SQLite hoặc Telegram |
| `backend/` | FastAPI, SQLite, Telegram, camera monitor và ghép pipeline |
| `frontend/` | Dashboard trạng thái, live view, lịch sử và xác nhận sự kiện |
| `scripts/` | Demo, chuẩn bị dữ liệu, train, đánh giá, benchmark, promote model |
| `tests/` | Unit và integration tests |

`ai/config.py` là nguồn cấu hình `FALLGUARD_*`. Mặc định: chuỗi 30 frame, ngưỡng 0.80, 8 cửa sổ liên tiếp, cooldown 30 giây. Checkpoint được promote có ngưỡng 0.90 trong sidecar; khi chạy checkpoint đó phải đặt ngưỡng phục vụ tương ứng. Mock model chỉ dùng cho demo/test hoặc fallback, không phải dự đoán đã huấn luyện. Camera monitor mặc định tắt; hàng đợi có giới hạn và bỏ frame cũ khi xử lý chậm.

## API và riêng tư

FastAPI (`backend/main.py`, `backend/api/routes.py`) cung cấp `/health`, `/status`, `/predict`, `/events`, `/events/{id}`, `/events/{id}/audit`, `/pose/latest` và `/camera/preview`. `/predict` nhận 33 landmark hoặc đọc lại bộ đệm hiện có; đọc lại không tạo thêm sự kiện. `/status` cho biết model, camera, nguồn camera, pipeline và Telegram. API key là tùy chọn qua `FALLGUARD_API_KEY`, mặc định để trống cho môi trường cục bộ. Telegram mặc định dry-run.

SQLite lưu metadata sự kiện và audit log trạng thái. `FALLGUARD_STORE_RAW_VIDEO=false` là ràng buộc riêng tư: raw frame không được ghi ra đĩa. Dashboard mặc định chỉ hiển thị skeleton. Camera preview phải bật riêng bằng `FALLGUARD_ENABLE_VIDEO_PREVIEW=true`: backend chỉ giữ frame mới nhất trong RAM; `/camera/preview` trả một JPEG với `Cache-Control: no-store`, hỗ trợ `overlay` và `mirror`. Endpoint trả `403` khi tắt, `404` khi chưa có frame, và yêu cầu API key nếu auth được bật. `/pose/latest` luôn chỉ chứa landmark. Khi bật preview, pixel camera xuất hiện trên dashboard dù không lưu file.

Khi cảnh báo Telegram được gửi thật, `FALLGUARD_TELEGRAM_SEND_PHOTO=true` (mặc định) đính kèm JPEG của đúng frame xác nhận té ngã; nội dung cảnh báo nằm trong caption. Ảnh không lưu cục bộ nhưng được tải lên Telegram. Sự kiện từ landmark API không có ảnh và dùng tin chữ; khi gửi ảnh thất bại, hệ thống thử gửi chữ. Đặt biến này thành `false` để chỉ gửi chữ.

## Dữ liệu, kết quả và giới hạn

- CAUCAFall v5 là dữ liệu chính: 100 clip, 10 người. Việc chia train/validation/test theo người hoặc recording để tránh rò rỉ các cửa sổ gần trùng lặp. Tăng sáng tối mặc định bật; augmentation skeleton có sẵn nhưng mặc định tắt.
- 5-fold Leave-2-Subjects-Out trên CAUCAFall: baseline LSTM F1 **0.8832 ± 0.0967** trên bộ raw và **0.8990 ± 0.0812** trên bộ đã tăng sáng. Đây là kết quả theo cửa sổ, không phải bảo đảm hiệu năng cảnh báo ngoài thực tế. Xem `reports/caucafall_5fold_cv.md` và `reports/caucafall_enhanced_5fold_cv.md`.
- Đánh giá zero-shot trên UR Fall với chính sách falling + lying: baseline LSTM F1 **0.2687 ± 0.0525**; các biến thể trong báo cáo đạt khoảng 0.27–0.30. Khoảng cách miền dữ liệu vẫn là hạn chế lớn. Xem `reports/urfall_external_evaluation.md`.
- Đã có CPU benchmark bằng clip và bộ test tự động. Chưa có bằng chứng soak test dài với webcam thật hoặc xác nhận gửi Telegram thật trong môi trường này. `reports/`, checkpoint trong `models/` và dữ liệu trong `data/` (trừ placeholder) được git-ignore; clone mới không có sẵn các artefact này.

## Chạy và kiểm tra

```bash
./run.sh setup          # tạo venv, cài dependencies, tải MediaPipe asset
./run.sh demo           # demo offline, không cần camera hoặc checkpoint
./run.sh both           # backend :8000 + dashboard :8501 theo .env
./run.sh demo-backup    # clip dự phòng + checkpoint thật; cần artefact cục bộ
./run.sh test           # pytest mặc định bỏ marker slow
```

`./run.sh both` dùng `.env` và dừng cả hai tiến trình khi nhấn Ctrl-C. Để theo dõi webcam, bật `FALLGUARD_ENABLE_MONITOR=true`; để xem pixel camera trên dashboard, bật thêm `FALLGUARD_ENABLE_VIDEO_PREVIEW=true`. `demo-backup` dùng checkpoint `models/caucafall_lstm_v2.keras`, clip `data/raw/benchmarks/caucafall_400f.avi` và database demo riêng; lệnh kiểm tra artefact trước khi chạy.

Collection ngày 2026-12-16: **587 tests**, gồm **576 được chọn mặc định** và **11 `slow` bị bỏ qua**. Collection thành công; lần cập nhật tài liệu này chưa chạy toàn bộ test suite.

## Tài liệu nên đọc tiếp

| Nhu cầu | Tệp |
|---|---|
| Thiết lập và vận hành | `README.md`, `Use.md`, `.env.example`, `run.sh` |
| Yêu cầu, quyết định và tình trạng | `PRD.md`, `IMPLEMENTATION_PLAN.md`, `IMPLEMENTATION_STATUS.md` |
| Kiến trúc, API, model và riêng tư | `docs/architecture.md`, `docs/api.md`, `docs/model.md`, `docs/privacy.md` |
| Dữ liệu và đánh giá | `docs/DATASET_PIPELINE.md`, `reports/*.md` (artefact cục bộ) |
| Triển khai và kiểm thử | `docs/deployment.md`, `docs/testing.md`, `tests/` |

Ưu tiên tiếp theo: cải thiện độ tổng quát giữa các tập dữ liệu, kiểm tra dài hạn với camera thật, đo false alarm trong môi trường sử dụng và diễn tập quy trình người nhận cảnh báo.
