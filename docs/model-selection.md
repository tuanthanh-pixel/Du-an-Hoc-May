# Bước 4 — Chọn mô hình

## Quyết định

Chọn **YOLO11n** làm kiến trúc chung cho hai nhánh thí nghiệm, khởi tạo từ trọng số pretrained `yolo11n.pt`:

| Nhánh | Cấu hình | Mục đích |
|---|---|---|
| Baseline | YOLO11n tiêu chuẩn | Mốc so sánh chất lượng phát hiện, tốc độ và độ hiệu chuẩn |
| Đề xuất | YOLO11n với EDL ở nhánh phân loại lớp của các detection dương đã ghép với ground truth | Ước lượng bất định lớp; giữ nguyên hồi quy hộp và objectness |

Danh sách lớp lấy từ `data.yaml`: `0=smoke`, `1=fire`. Đặc tả máy đọc được nằm trong `configs/model_selection.yaml`.

## Phạm vi EDL

Với mỗi detection dương, nhánh phân loại đề xuất xuất evidence không âm qua Softplus. Cộng prior Dirichlet đơn vị để tạo tham số `alpha`; xác suất lớp là `alpha / sum(alpha)` và vacuity (độ bất định) là `K / sum(alpha)`, với `K=2`. Hồi quy bounding box tiếp tục dùng loss YOLO hiện tại. Objectness cũng giữ loss hiện tại để không trộn quyết định có/không có đối tượng với độ bất định của lớp.

EDL chưa được tích hợp vào mã Ultralytics. Đây là quyết định kiến trúc cho bước 4, không phải tuyên bố rằng mô hình đã huấn luyện hay đã có chỉ số uncertainty hợp lệ. Khi triển khai, cần xử lý loss EDL trên các anchor/điểm dương được gán nhãn, bỏ qua mẫu không có positive cho loss phân loại, và kiểm tra riêng forward, backward, validation, NMS, checkpoint và export. Không chỉnh trực tiếp `site-packages`.

## Lý do chọn

- Bản `n` tạo baseline nhỏ, giữ cùng backbone và kích thước mô hình cho phép so sánh công bằng với nhánh đề xuất.
- EDL phù hợp với mục tiêu một lượt suy luận và tạo một điểm bất định phân loại trực tiếp.
- Chỉ thay nhánh phân loại trước giúp giới hạn thay đổi và khoanh vùng ảnh hưởng lên phát hiện; localization và objectness có thể được đối chiếu trực tiếp.
- Tập dữ liệu có nhiều hộp nhỏ. Chưa quyết định tăng kích thước ảnh, dùng bản `s`, thêm head P2 hay tiled inference; các lựa chọn này cần benchmark riêng sau khi có baseline.

## Điều kiện trước khi huấn luyện

1. Cài đặt/tích hợp EDL ngoài `site-packages` và ghi lại phiên bản Ultralytics/PyTorch thực tế.
2. Chạy kiểm tra kỹ thuật theo từng phần: forward, loss/backward, validation, NMS và lưu/đọc checkpoint; thử export nếu cần triển khai ONNX.
3. Dùng cùng split, seed, kích thước ảnh và pipeline đánh giá cho hai nhánh. Không dùng test để chọn cấu hình.
4. Báo cáo mAP@50, mAP@50:95, precision, recall, latency/FPS và calibration/uncertainty trên validation; chỉ đánh giá cuối sau khi xử lý rò rỉ near-duplicate đã ghi trong `reports/eda/eda.md`.

Các giá trị epoch, batch, optimizer, loss weight/KL schedule, kích thước ảnh cuối và ngưỡng cảnh báo chưa được chốt ở bước này.
