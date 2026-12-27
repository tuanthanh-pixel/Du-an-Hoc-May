# Kiến trúc YOLO11n và Beta EDL

Canh Rừng xử lý một ảnh hoặc từng khung hình video. Đầu ra gồm quyết định cho toàn ảnh, các hộp khói hoặc lửa và ước lượng rủi ro từng hộp. Nhóm dùng YOLO11n để chạy được cả trên máy có GPU và trình duyệt dùng CPU.

## Từ ảnh đến cảnh báo

![Hai nhánh YOLO và Beta dùng chung đặc trưng. E8 quyết định trên ảnh và E7b ước lượng rủi ro từng hộp.](../diagrams/model.svg)

| Bước | Xử lý | Mã liên quan |
|---|---|---|
| Đầu vào | Giữ tỷ lệ ảnh, thêm viền, đưa về RGB 640 × 640 và chia 255 | [Tiền xử lý](../../src/inference.py) |
| Phát hiện | YOLO11n dự đoán tọa độ và điểm sigmoid cho khói (0), lửa (1) | [Nhánh Beta](../../src/edl_beta.py) |
| Bất định | Nhánh song song học bằng chứng ủng hộ và phản đối từng lớp, trả về p và u | [Công thức](uncertainty.md) |
| Lọc hộp | NMS dùng confidence từ 0,001, IoU 0,7 và tối đa 300 hộp | [Dự đoán ảnh](../../src/risk/alert_risk.py) |
| Quyết định ảnh | E8 kết hợp confidence, lớp, tương tác, số hộp, điểm các hộp cùng và khác lớp cùng log(u) | [Hệ số E8](../../reports/e8/demo.json) |
| Giải thích hộp | E7b kết hợp hình học, độ hỗ trợ trước NMS, quan hệ giữa các hộp và log(u) với xác suất ảnh dương để tính `fp_risk` | [Hệ số E7b](../../reports/e7b/demo.json) |

Giữ nguyên đường dẫn `src.edl_beta` và `src.edl_model`. Checkpoint PyTorch và các lớp kế thừa còn phụ thuộc vào hai mô-đun này.

## Ba trạng thái của một ảnh

- **no_candidate** — Không còn hộp đạt confidence 0,01. Hệ thống không tính điểm nền.
- **review** — Có ứng viên nhưng điểm cảnh báo thấp hơn ngưỡng E8.
- **alert** — Điểm cảnh báo đạt ít nhất 0,6950797158083031 với cấu hình chính, mục tiêu recall 90%.

Với ảnh có ứng viên, `background_risk` bằng một trừ điểm cảnh báo. Giao diện chỉ vẽ hộp từ confidence 0,25. Vì vậy có thể nhận cảnh báo dù chưa có hộp hiển thị. E7b giữ nguyên quyết định E8 và điểm confidence của YOLO.

## Hai cách chạy

![Bản local dùng PyTorch. Bản web tải ONNX từ Pages và chạy trên thiết bị. Tin thật đi qua Pages Function, D1 và Telegram.](../diagrams/system.svg)

[Python](../deployment/local.md) đọc checkpoint trên máy chủ cục bộ. [Bản trình duyệt](../deployment/onnx.md) dùng ONNX Runtime Web và thực hiện hậu xử lý trên thiết bị. Kiểm tra sự nhất quán bằng bộ 128 ảnh RGB. [Quy tắc video](../evaluation/video.md) quyết định khi nào một cảnh báo trở thành sự kiện lặp lại đủ điều kiện gửi tin.
