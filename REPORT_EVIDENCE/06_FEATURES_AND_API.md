# Tính năng và API

## Tính năng đã xác minh từ mã

- Nhận camera/video hoặc landmarks đưa trực tiếp; xử lý ánh sáng yếu trước MediaPipe; chấm xác suất FALL/NORMAL bằng checkpoint Keras, với mock backend phục vụ kiểm thử ([video_source.py](../ai/sources/video_source.py), [pipeline.py](../ai/inference/pipeline.py)).
- Gộp cửa sổ liên tiếp thành sự kiện, lưu SQLite trước khi cảnh báo Telegram; cảnh báo có thể kèm ảnh JPEG trong RAM, nếu gửi ảnh lỗi có thử bản text ([fall_detector.py](../ai/inference/fall_detector.py), [inference_service.py](../backend/services/inference_service.py), [telegram.py](../backend/alerts/telegram.py)).
- Dashboard Streamlit xem trạng thái, sự kiện, skeleton và tùy chọn camera preview ([streamlit_app.py](../frontend/streamlit_app.py)).
- Lưu lịch sử đổi trạng thái sự kiện trong audit log, API cho phép xác nhận hoặc đánh dấu false positive ([repository.py](../backend/database/repository.py), [routes.py](../backend/api/routes.py)).

## API theo mã hiện tại

| Phương thức | Đường dẫn | Chức năng/điều kiện |
|---|---|---|
| GET | `/health` | liveness, `ok` hoặc `degraded` |
| GET | `/status` | trạng thái model, camera, pipeline, Telegram, sự kiện |
| POST | `/predict` | nhận 33 landmarks × 4 hoặc chấm buffer; buffer chưa đủ trả 409 |
| GET | `/events` | danh sách, phân trang/lọc |
| GET | `/events/{event_id}` | chi tiết sự kiện |
| GET | `/events/{event_id}/audit` | lịch sử đổi trạng thái |
| PATCH | `/events/{event_id}` | đổi `detected`/`alerted`/`acknowledged`/`false_positive` |
| GET | `/pose/latest` | landmarks skeleton mới nhất, 404 khi chưa có |
| GET | `/camera/preview` | JPEG trong RAM, 403 nếu preview tắt, 404 nếu chưa có frame |

Nguồn [routes.py](../backend/api/routes.py), [schemas.py](../backend/api/schemas.py). `PredictRequest` có trường `threshold` nhưng handler hiện dùng ngưỡng cấu hình, không thấy áp dụng trường này ([schemas.py](../backend/api/schemas.py), [routes.py](../backend/api/routes.py)); client không nên cho rằng nó đổi ngưỡng suy luận. `camera_id` và `timestamp` trong request được dùng ở phản hồi, cần kiểm tra thêm nếu muốn xem chúng có thay đổi metadata sự kiện hay không.

## Trạng thái triển khai local

**Đã xác minh từ `.env` và `Settings`:** monitor và preview bật, backend Keras, checkpoint CaucaFall v2, Telegram có đủ cấu hình và không dry run; API key hiện rỗng nên xác thực tắt, CORS hiện `*`. Không lộ credential tại báo cáo này. **Chưa kiểm chứng:** API có đang nghe cổng 8000, camera có kết nối, Telegram có gửi thành công, UI hoạt động với đúng cấu hình hiện tại. [main.py](../backend/main.py), [config.py](../ai/config.py).
