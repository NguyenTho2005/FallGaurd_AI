# Kết quả kiểm thử

## Phạm vi

Kiểm kê đọc [pytest.ini](../pytest.ini), các tệp `tests/unit/`, `tests/integration/` và báo cáo lưu tại `reports/`. Bộ test mặc định loại marker `slow`; các test chậm gồm huấn luyện tích hợp nên không chạy trong đợt kiểm kê này. Không dùng webcam, không gửi Telegram, không train lại.

## Kết quả chạy tại local ngày 2026-12-17

Lệnh đầy đủ: `timeout 120 .venv/bin/pytest -vv -m 'not slow' --disable-warnings`. Pytest thu thập **591 test, bỏ chọn 11 slow, chọn 580**. Tiến trình dừng ở `tests/integration/test_api.py::test_index_lists_the_endpoints` và bị `timeout` sau 120 giây (exit code 124), **chưa có test tích hợp nào được ghi là đạt**. Đây là giới hạn của lần chạy local, chưa đủ bằng chứng xác định nguyên nhân treo hoặc kết luận test đó lỗi. Lần thử toàn bộ trước đó cũng không có tiến triển và được ngắt thủ công.

Lệnh unit riêng: `.venv/bin/pytest -q tests/unit -m 'not slow' --disable-warnings` → **480 passed, 1 deselected, 38,03 giây**, exit code 0. Lệnh riêng `tests/unit/test_config.py` → **35 passed**, exit code 0. Test unit chứng minh các kiểm tra mã tương ứng qua, không thay thế kiểm tra tích hợp với webcam/Telegram hoặc đánh giá độ chính xác trên dữ liệu thực.

Các báo cáo ML trong `reports/` là sản phẩm đánh giá lịch sử, không phải kết quả của lệnh pytest vừa nêu. Số test được nêu trong README là thông tin lịch sử, chưa thay thế kết quả chạy hiện tại. Các test tập trung vào preprocessing, event confirmation, split/leakage, storage, API, dashboard và cảnh báo, xem [cấu hình pytest](../pytest.ini) và [cây tests](../tests/).

## Kiểm tra tĩnh và giới hạn

**Đã xác minh tại local:** 34 tệp `.keras` đi cùng 34 sidecar `.meta.json`; pose asset có mặt; 3 manifest processed có 100, 100 và 70 dòng; `data/fallguard.db` có 22 sự kiện và 21 dòng audit ở thời điểm đọc, `data/demo.db` rỗng. Chỉ kiểm tra số lượng và cấu trúc, không xem đây là tỷ lệ dự đoán đúng. [models](../models/), [data/processed](../data/processed/), [repository.py](../backend/database/repository.py).

**Chưa kiểm chứng:** toàn bộ nhãn video bằng mắt, checkpoint load và inference thực với camera hiện tại, trạng thái API đang chạy, gửi Telegram và hiệu năng hiện hành. Không thực hiện các bước tạo dữ liệu hay huấn luyện vì yêu cầu chỉ kiểm tra.
