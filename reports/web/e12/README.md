# E12 · Mô phỏng thông báo theo sự kiện

Phát lại [534 mẫu E11a](../../video/e11a/with_risks/frames.csv) từ 20 clip ở khoảng 1 Hz. Mỗi clip là một phiên độc lập, lấy thời gian video thay cho thời gian thực khi phát liên tục ở tốc độ 1×. Không chạy lại YOLO, không gán nhãn mới. Bảng đếm thông báo đủ điều kiện mô phỏng. Số tin gửi thật bằng 0.

| Nhóm | Mẫu | Mẫu E8 báo | Sự kiện | Đạt mức lặp lại | Thông báo mô phỏng |
|---|---:|---:|---:|---:|---:|
| 5 clip nền | 109 | 17 | 3 | 2 | 2 |
| 12 clip đang có khói hoặc lửa | 355 | 263 | 15 | 13 | 12 |
| 3 clip chưa gán nhãn | 70 | 35 | 2 | 2 | 2 |
| Tổng | 534 | 315 | 20 | 17 | 16 |

E12 gộp các mẫu báo thành sự kiện. Mỗi sự kiện đạt mức lặp lại có tối đa một thông báo. Khoảng chờ 30 giây chặn một thông báo trong phép phát lại này. Quy tắc không thay đổi quyết định E8. Không dùng chênh lệch 315 mẫu và 16 thông báo để tính tỷ lệ giảm báo giả.

11/12 clip đang có khói hoặc lửa có ít nhất một thông báo. Video_016 vẫn bị bỏ sót. Video_001 và video_002 là hai clip nền tạo thông báo giả. Dữ liệu chưa có mốc khởi phát để đo độ trễ phát hiện. Nếu người dùng chạy liên tiếp nhiều clip trong một thẻ, thời gian chờ được giữ khi đổi nguồn nên số thông báo có thể khác bảng.

## Phát hành

Ngày 26/12/2026, commit `8c122fb`, [bản Pages a5f62b63](https://a5f62b63.canh-rung.pages.dev/). Cả 17 tệp phục vụ qua HTTPS trên [tên miền chính](https://canh-rung.pages.dev/) khớp bản dựng. Đã qua 21 kiểm thử JavaScript và 3 kiểm thử đóng gói Python, bao gồm âm thanh và IndexedDB giả lập. Chưa kiểm tra trực tiếp loa, webcam hay hiển thị trên thiết bị thật trong lượt phát hành này.

[Chi tiết theo clip](replay.json) · [Đối chiếu HTTPS](checks.json) · [Quy tắc E12](../../../docs/deployment/local.md)
