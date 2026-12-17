# Kết quả thực nghiệm

Các số dưới đây được **xác minh là có trong JSON/sidecar local và đối chiếu phép tính đơn giản**, nhưng là **kết quả lịch sử**, chưa chạy lại suy luận toàn bộ dataset trong đợt kiểm kê 2026-12-17. Đơn vị đánh giá ML là **cửa sổ 30 frame**, trừ khi ghi rõ chuỗi. Không suy rộng thành hiệu quả vận hành ở cấp sự kiện/người bệnh.

## CaucaFall, test tách chủ thể 6/2/2

| Checkpoint | Ngưỡng | Test windows | Precision | Recall | F1 | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---|
| LSTM gốc | 0,80 | 310 | 0,9643 | 0,9310 | 0,9474 | 220/3/6/81 |
| BiLSTM gốc | 0,80 | 310 | 0,9767 | 0,9655 | 0,9711 | 221/2/3/84 |
| LSTM v2, đang trỏ từ `.env` | 0,90 chọn trên validation | 310 | 0,9880 | 0,9425 | 0,9647 | xem sidecar |

Nguồn [CaucaFall evaluation](../reports/caucafall_evaluation.json), [LSTM v2 metadata](../models/caucafall_lstm_v2.meta.json). Test chỉ có chủ thể s01 và s07 (đều sáng); validation gồm s06 tối và s10. Ở ngưỡng 0,80, recall validation s06 là 0,5538 với LSTM và 0,4615 với BiLSTM. F1 0,9711 của BiLSTM **không** là kết quả của checkpoint đang phục vụ. F1 0,9647 của v2 dựa trên preprocessing theo lần huấn luyện gốc; cấu hình hiện bật tăng sáng nên chưa được xác nhận cho đúng tổ hợp hiện hành.

## CaucaFall 5 fold theo chủ thể

| Bộ landmarks | Model | F1 trung bình ± độ lệch chuẩn | Recall trung bình ± độ lệch chuẩn |
|---|---|---:|---:|
| Gốc | LSTM baseline | 0,8832 ± 0,0967 | 0,8583 ± 0,1602 |
| Gốc | LSTM augmented | 0,8755 ± 0,0980 | 0,8507 ± 0,1673 |
| Gốc | BiLSTM augmented | 0,8718 ± 0,0960 | 0,8619 ± 0,1717 |
| Tăng sáng | LSTM baseline | 0,8990 ± 0,0812 | 0,8854 ± 0,1422 |
| Tăng sáng | LSTM augmented | 0,8965 ± 0,0828 | 0,8832 ± 0,1379 |
| Tăng sáng | BiLSTM augmented | 0,8940 ± 0,0605 | 0,8894 ± 0,1206 |

Nguồn [CV gốc](../reports/caucafall_5fold_cv.json), [CV tăng sáng](../reports/caucafall_enhanced_5fold_cv.json). Năm fold, mỗi fold 2 chủ thể test; ngưỡng riêng được chọn trên validation. F1 cải thiện trong báo cáo tăng sáng là so sánh hai thí nghiệm đã lưu, **không** là bằng chứng rằng v2 hiện hành, vốn học từ ảnh gốc, nhận ảnh tăng sáng sẽ đạt F1 tương ứng. Độ lệch chuẩn giữa 5 fold không phải khoảng tin cậy. Subject s08 tối có recall baseline 0,4921 trên dữ liệu gốc và 0,6190 trên dữ liệu tăng sáng; còn subject s03 ở fold đó vẫn chỉ 0,6200/0,5800 tương ứng theo hai báo cáo.

## Kiểm tra ngoài miền UR Fall

Các checkpoint CV học trên CaucaFall được chấm trên UR Fall theo chính sách `falling_lying`; [báo cáo](../reports/urfall_external_evaluation.json) ghi F1 trung bình 0,2687 (baseline LSTM), 0,2830 (augmented LSTM), 0,3018 (augmented BiLSTM). Recall chuỗi ngã tương ứng 13/30, 14/30, 16/30; báo nhầm trên chuỗi ADL 19/40, 19/40, 21/40 theo [bản đọc được](../reports/urfall_external_evaluation.md). Chênh lệch lớn so với CaucaFall là bằng chứng **không tổng quát tốt sang dataset này**; không được dùng F1 CaucaFall như cam kết hiệu năng thực địa.

## Ánh sáng yếu, tốc độ và synthetic

[A/B ngưỡng 85](../reports/lowlight_ab_t85.json) ghi pose detection ở phòng 0 lux từ 66,54% lên 74,21% (+7,67 điểm phần trăm), 4.265 frame tối, thêm 11,69 ms/frame; control sáng không đổi. Hai [thí nghiệm](../reports/lowlight_ab.json) [trước đó](../reports/lowlight_ab_midlight.json) cho kết quả 0 hoặc âm vì khác mẫu/độ sáng/ngưỡng. [Parity s06](../reports/lowlight_parity_s06.json) và [s08](../reports/lowlight_parity_s08.json) chứng minh feature shift khi dùng checkpoint gốc với ảnh tăng sáng; do đó cải thiện pose detection không tự động là cải thiện phát hiện ngã của model hiện hành.

[Benchmark CPU lịch sử](../reports/benchmark_real_cpu.json): 400 frame/58,50 giây, 6,84 FPS trên máy ghi trong tệp; chưa chạy lại và không khẳng định FPS của môi trường hiện tại. [Báo cáo synthetic](../reports/SYNTHETIC_evaluation_metrics.json) có F1 0,7143/74 cửa sổ: chỉ kiểm tra pipeline, tuyệt đối không là kết quả trên người thật.
