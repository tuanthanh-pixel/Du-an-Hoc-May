# Bước 5 — Huấn luyện baseline

## Cấu hình lần chạy đầu

Baseline là YOLO11n tiêu chuẩn, không có EDL hay nhánh uncertainty. Cấu hình ở `configs/baseline_train.yaml` dùng trọng số COCO `yolo11n.pt`, tối đa 100 epoch và Early Stopping với `patience=10` (dừng nếu validation không cải thiện trong 10 epoch liên tiếp), seed 3407 và ảnh 640 px. Batch `-1` để Ultralytics tự chọn theo bộ nhớ thiết bị. Đây là cấu hình khởi đầu để lấy mốc, chưa phải cấu hình tối ưu.

Lệnh chạy từ thư mục gốc:

```powershell
python src/train_baseline.py
```

Có thể ghi đè số epoch, kích thước ảnh, batch hoặc thiết bị bằng `--epochs`, `--imgsz`, `--batch`, `--device`. Mọi lần chạy được đặt trong thư mục mới dưới `runs/baseline/`; không bật ghi đè thư mục cũ.

## Đầu ra và báo cáo

Ultralytics lưu checkpoint tốt nhất/cuối, CSV chỉ số theo epoch, đồ thị và validation plots trong thư mục run. Script bổ sung `experiment_metadata.json` với cấu hình hiệu lực, phiên bản thư viện, thông tin CUDA và revision Git. Script chỉ huấn luyện và validation; không đánh giá tập test chính thức.

Đã cài Ultralytics 8.4.239 và tải `yolo11n.pt`. Môi trường có PyTorch 2.6.0 CPU-only trên Intel Core i7-9750H, không có CUDA. Đã khởi tạo baseline và xác nhận dữ liệu/nhãn được nạp; dừng trong epoch đầu vì tốc độ quan sát được khoảng 12 giây/batch (872 batch/epoch), nên cấu hình 100 epoch không khả thi trên CPU này. Chưa có checkpoint epoch hoàn chỉnh hay chỉ số baseline; các ảnh batch chẩn đoán nằm trong run chưa hoàn tất.

Để có báo cáo baseline đầy đủ, chạy script trên môi trường có GPU phù hợp hoặc quyết định một cấu hình CPU rút gọn riêng và ghi rõ đó không phải cùng giao thức 100 epoch. Không dùng lần chạy bị dừng này làm mốc so sánh. Trước khi so sánh mô hình cải tiến, giữ nguyên split và cấu hình baseline, rồi ghi mọi thay đổi vào một run mới.
