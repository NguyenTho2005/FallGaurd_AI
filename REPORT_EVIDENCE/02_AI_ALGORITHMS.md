# Thuật toán AI và suy luận

## Đã xác minh từ mã

MediaPipe Tasks PoseLandmarker lấy tối đa 1 người theo cấu hình local; nếu độ sáng trung bình dưới 85/255, pipeline tăng sáng LAB-CLAHE và adaptive gamma trước ước lượng pose ([pose_estimator.py](../ai/pose/pose_estimator.py), [low_light.py](../ai/pose/low_light.py)). Đây là xử lý ảnh, không phải mô hình phát hiện ngã.

Landmarks `(33,4)` gồm `x,y,z,visibility` được lọc theo visibility 0,5, lấy tâm hông làm gốc, chia theo độ dài thân và có nhánh tọa độ xoay thân thẳng đứng. 12 đặc trưng động học lấy từ nhánh **chưa xoay** để giữ góc nghiêng; vector gồm 99 tọa độ + 33 cờ hợp lệ + 12 động học + 1 cờ pose = **145**, feature spec `1.0.0`. Frame không có pose thành vector 0 ([pose_normalizer.py](../ai/preprocessing/pose_normalizer.py), [pose_preprocessor.py](../ai/preprocessing/pose_preprocessor.py)).

[lstm.py](../ai/models/lstm.py) định nghĩa LSTM một chiều và BiLSTM: BatchNormalization → LSTM/BiLSTM 64 units → Dropout → Dense 32 ReLU → sigmoid một xác suất ngã. Checkpoint local `caucafall_lstm_v2` có 56.453 tham số theo [sidecar](../models/caucafall_lstm_v2.meta.json). [predictor.py](../ai/models/predictor.py) kiểm tra feature spec, kích thước 145 và 30 frame trước suy luận; mock model là heuristic riêng, không phải checkpoint đã học.

Trực tuyến, mỗi frame mới tạo một cửa sổ trượt 30 frame. Khi đủ tín hiệu, xác suất ≥0,90 trên 8 lần chấm liên tiếp mới xác nhận sự kiện; cooldown 30 giây. `POST /predict` không gửi landmarks chỉ chấm lại buffer, không tăng bộ đếm xác nhận ([sequence_buffer.py](../ai/inference/sequence_buffer.py), [fall_detector.py](../ai/inference/fall_detector.py), [routes.py](../backend/api/routes.py)). Số đo đánh giá offline trên các cửa sổ **không** tự chứng minh precision/recall ở cấp sự kiện trực tuyến.

## Trạng thái bằng chứng

**Lịch sử:** checkpoint chính được huấn luyện từ CaucaFall landmarks gốc và có ngưỡng 0,90 chọn trên validation ([sidecar](../models/caucafall_lstm_v2.meta.json)). Cấu hình hiện bật tăng sáng, trong khi [parity s06](../reports/lowlight_parity_s06.md) và [s08](../reports/lowlight_parity_s08.md) cho thấy tăng sáng làm thay đổi đặc trưng và xác suất với checkpoint huấn luyện trên ảnh gốc. Vì vậy F1 offline trong sidecar chưa xác nhận hiệu năng của đúng chuỗi tiền xử lý đang phục vụ.

**Chưa kiểm chứng:** độ chính xác/ngưỡng ở webcam local, thời gian phát hiện từ lúc bắt đầu ngã, độ nhạy với người già hoặc các môi trường khác. CaucaFall chủ yếu gắn nhãn trạng thái nằm/ngã; không nên diễn giải kết quả cửa sổ thành thời gian cảnh báo sớm ([báo cáo CV](../reports/caucafall_5fold_cv.md)).
