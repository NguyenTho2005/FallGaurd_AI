# Dataset và huấn luyện

## Kiểm kê local đã xác minh

| Tập | Tệp hiện có | Tóm tắt từ manifest/ingestion | Vai trò |
|---|---|---|---|
| CaucaFall v5 gốc | 100 `.npy` + 100 sidecar, manifest 100 dòng | 10 chủ thể, 50 clip fall + 50 non-fall, 19.877 frame, pose 16.995/19.877 (85,50%) | train/val/test theo chủ thể |
| CaucaFall tăng sáng | 100 `.npy` + 100 sidecar, manifest 100 dòng | cùng 19.877 frame, pose 17.300/19.877 (87,04%) | thí nghiệm train/serve parity |
| UR Fall | 70 `.npy` + 70 sidecar, manifest 70 dòng | 30 chuỗi fall + 40 ADL, 11.936 frame, pose 8.285/11.936 (69,41%) | kiểm tra ngoài miền |
| Synthetic | clip mẫu tại `data/samples/clips` | 19 `.avi` | kiểm thử pipeline, không là bằng chứng độ chính xác thực |

Nguồn: [manifest CaucaFall](../data/processed/caucafall/manifest.csv), [summary CaucaFall](../data/processed/caucafall/ingestion_summary.json), [summary tăng sáng](../data/processed/caucafall_enhanced/ingestion_summary.json), [manifest UR Fall](../data/processed/ur_fall/manifest.csv), [summary UR Fall](../data/processed/ur_fall/ingestion_summary.json). Số lượng tệp và dòng đã kiểm tại local; chất lượng từng nhãn/frame chưa được kiểm thủ công. DOI và giấy phép CaucaFall là thông tin ghi trong metadata local, chưa xác thực độc lập qua nhà phát hành.

## Cách tạo dữ liệu học

[dataset.py](../ai/training/dataset.py) tạo cửa sổ 30 frame, stride 10 trong các lần đánh giá thực; giữ frame thiếu pose thành 0. Nếu có nhãn theo frame, một cửa sổ là fall khi tỷ lệ frame fall đạt ngưỡng `FALL_LABEL_WINDOW_RATIO`; nếu không dùng nhãn clip. Chia train/validation/test theo `group_id` để không trùng group, có assert kiểm tra rò rỉ. [cv.py](../ai/training/cv.py) tạo 5 fold, mỗi fold 6 chủ thể train, 2 validation, 2 test; 10 chủ thể xuất hiện trong test đúng một lần. [augmentation.py](../ai/training/augmentation.py) có mirror, jitter, dropout và co giãn tốc độ, chỉ áp dụng trên train sau chia nhóm.

## Các lần huấn luyện đã lưu (lịch sử)

- [CaucaFall LSTM](../models/caucafall_lstm.meta.json) và [BiLSTM](../models/caucafall_bilstm.meta.json): 1.743 cửa sổ; split 1.020/413/310; 20 epochs cấu hình sidecar; đánh giá test ở ngưỡng 0,80.
- [LSTM v2](../models/caucafall_lstm_v2.meta.json): CaucaFall, không augmentation; 60 epochs theo `promotion` (metadata `hyperparameters.epochs=20` là giá trị cấu hình chung, nên cần đọc `promotion.epochs` cho lần chạy này); threshold validation 0,90. Đang là checkpoint trỏ từ `.env`.
- [CV gốc](../reports/caucafall_5fold_cv.json) và [CV tăng sáng](../reports/caucafall_enhanced_5fold_cv.json): 5 fold, 40 epochs được ghi trong báo cáo; mỗi bộ có 15 checkpoint fold.
- [fallguard_lstm](../models/fallguard_lstm.meta.json): synthetic; chỉ smoke test, không dùng để chứng minh độ chính xác trên người thật.

Không huấn luyện lại trong đợt kiểm tra này. Chưa xác minh độc lập rằng mọi checkpoint được tạo đúng bởi script và dữ liệu metadata nêu; các số huấn luyện là chứng cứ lịch sử từ sidecar. Đánh giá UR Fall dùng 2 chính sách nhãn `falling_lying` và `lying_only`; ADL luôn âm tính ([báo cáo UR Fall](../reports/urfall_external_evaluation.json)).
