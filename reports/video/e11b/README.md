# E11b · Phân cấp cảnh báo khi xem video

E11b giữ nguyên mô hình YOLO11n Beta EDL, ngưỡng E8 và rủi ro hộp E7b. Dùng [giao diện cục bộ](../../../docs/deployment/local.md) để phân biệt lần báo ban đầu và tín hiệu lặp lại. Không chờ đủ phiếu trước khi hiển thị cảnh báo.

## Đối chiếu trên dữ liệu đã lưu

Phát lại quyết định E8 của [534 mẫu E11a](../e11a/with_risks/frames.csv), khoảng một mẫu mỗi giây, phân nhóm theo [20 clip](../e11a/with_risks/clips.csv). Đặt lại phiếu ở đầu mỗi clip. Đơn vị trong bảng là **mẫu**, một cảnh có thể xuất hiện nhiều lần.

| Nhóm | Báo ban đầu | Báo lặp lại | Cần kiểm tra | Không có ứng viên | Tổng |
|---|---:|---:|---:|---:|---:|
| 5 clip nền | 4 | 13 | 47 | 45 | 109 |
| 12 clip đang có khói hoặc lửa | 18 | 245 | 84 | 8 | 355 |
| 3 clip chưa gán nhãn | 3 | 32 | 24 | 11 | 70 |
| **Tổng** | **25** | **290** | **155** | **64** | **534** |

- Cả 315 mẫu E8 báo đều được giữ. Mẫu hiện tại báo và có ít nhất một phiếu báo trong hai mẫu trước thì được gắn mức lặp lại. Mẫu dưới ngưỡng vẫn giữ quyết định E8, kể cả khi hai mẫu trước đều báo.
- Có **13/17 mẫu báo trên clip nền** được gắn mức lặp lại. Một cảnh dễ gây nhầm có thể đánh lừa mô hình nhiều lần. Hai cấp giúp người xem nhận biết tín hiệu kéo dài. Số báo giả tổng cộng giữ nguyên. Mức lặp lại không xác nhận có cháy.
- Kết quả 3 đợt báo giả của quy tắc bỏ phiếu độc lập trong [E11a](../e11a/README.md) không áp dụng cho E11b. Hai cấp giữ 7 đợt của E8 trên các clip nền. Chưa đo được thời gian từ lúc khói hoặc lửa xuất hiện.

## Tái lập

Từ thư mục gốc chạy `node --test tests/web/test_temporal.js`. Kiểm thử dùng [cùng mã với giao diện](../../../src/web/ui/temporal.js), đối chiếu cột `vote_2of3` và kiểm tra mọi quyết định E8. Cần CSV nêu trên để chạy phần đối chiếu. Không huấn luyện hoặc chọn lại ngưỡng.

Phát liên tục có thể bỏ mẫu khi máy bận. Trình duyệt và OpenCV có thể giải mã, thu nhỏ ảnh khác nhau. Bảng trên không đo tốc độ phát, độ trễ đầu cuối hay độ chính xác của một lượt chạy mới trên trình duyệt.
