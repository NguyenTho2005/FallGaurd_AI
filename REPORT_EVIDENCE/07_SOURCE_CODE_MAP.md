# Bản đồ mã nguồn và bằng chứng

| Khu vực | Tệp chủ chốt | Vai trò |
|---|---|---|
| Cấu hình, log | [ai/config.py](../ai/config.py), [ai/logging_config.py](../ai/logging_config.py) | Settings từ `.env`, log và che bí mật |
| Pose | [ai/pose/pose_estimator.py](../ai/pose/pose_estimator.py), [ai/pose/low_light.py](../ai/pose/low_light.py), [ai/pose/landmarks.py](../ai/pose/landmarks.py) | MediaPipe, tăng sáng, schema landmarks |
| Đặc trưng | [ai/preprocessing/pose_normalizer.py](../ai/preprocessing/pose_normalizer.py), [ai/preprocessing/pose_preprocessor.py](../ai/preprocessing/pose_preprocessor.py) | chuẩn hóa, vector 145 chiều |
| Model | [ai/models/lstm.py](../ai/models/lstm.py), [ai/models/predictor.py](../ai/models/predictor.py), [ai/models/mock_model.py](../ai/models/mock_model.py) | kiến trúc, load/contract, mock |
| Inference | [ai/inference/sequence_buffer.py](../ai/inference/sequence_buffer.py), [ai/inference/fall_detector.py](../ai/inference/fall_detector.py), [ai/inference/pipeline.py](../ai/inference/pipeline.py) | cửa sổ, xác nhận sự kiện, điều phối |
| Data/training | [ai/training/dataset.py](../ai/training/dataset.py), [ai/training/cv.py](../ai/training/cv.py), [ai/training/augmentation.py](../ai/training/augmentation.py), [ai/training/trainer.py](../ai/training/trainer.py) | nạp dữ liệu, chia nhóm, CV, train |
| Đánh giá | [ai/evaluation/evaluate.py](../ai/evaluation/evaluate.py), [scripts/evaluate_caucafall.py](../scripts/evaluate_caucafall.py), [scripts/evaluate_cross_dataset.py](../scripts/evaluate_cross_dataset.py) | metric, đánh giá nội/ngoài miền |
| Backend | [backend/main.py](../backend/main.py), [backend/api/routes.py](../backend/api/routes.py), [backend/api/schemas.py](../backend/api/schemas.py) | FastAPI, auth, route/schema |
| Vận hành | [backend/services/inference_service.py](../backend/services/inference_service.py), [backend/database/repository.py](../backend/database/repository.py), [backend/alerts/telegram.py](../backend/alerts/telegram.py) | monitor, SQLite, cảnh báo |
| UI | [frontend/streamlit_app.py](../frontend/streamlit_app.py), [frontend/live_pose.py](../frontend/live_pose.py) | dashboard và skeleton |
| Lệnh/test | [run.sh](../run.sh), [pytest.ini](../pytest.ini), [tests](../tests/) | launcher và test suite |

## Tệp bằng chứng ưu tiên

| Nhóm | Nguồn | Mức bằng chứng |
|---|---|---|
| Cấu hình hiện hành | `.env` (chỉ đọc giá trị không bí mật), [ai/config.py](../ai/config.py) | xác minh cấu hình tĩnh local; chưa xác minh runtime |
| Model hiện hành | [checkpoint v2](../models/caucafall_lstm_v2.keras), [metadata v2](../models/caucafall_lstm_v2.meta.json) | file tồn tại; metric trong metadata là lịch sử |
| Dữ liệu | [CaucaFall gốc](../data/processed/caucafall/manifest.csv), [CaucaFall tăng sáng](../data/processed/caucafall_enhanced/manifest.csv), [UR Fall](../data/processed/ur_fall/manifest.csv) | số lượng/summary xác minh local; nhãn chưa audit thủ công |
| Kết quả thực nghiệm | [single split](../reports/caucafall_evaluation.json), [CV gốc](../reports/caucafall_5fold_cv.json), [CV tăng sáng](../reports/caucafall_enhanced_5fold_cv.json), [UR Fall](../reports/urfall_external_evaluation.json), [low light](../reports/lowlight_ab_t85.json) | kết quả lịch sử trong artefact |
| Kiểm thử | [pytest.ini](../pytest.ini), [tests](../tests/) | code test hiện có; kết quả chạy trong báo cáo 05 |

Không đọc/in lại giá trị token, chat ID hoặc API key. Báo cáo chỉ tạo trong `REPORT_EVIDENCE/`; mã nguồn, model và logic dự án không bị chỉnh sửa.
