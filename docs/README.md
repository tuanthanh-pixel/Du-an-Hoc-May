# Tài liệu dự án

Thư mục này lưu mô tả đề tài, ghi chú kỹ thuật và các lỗi/điểm cần kiểm tra để những lần làm việc sau có thể tiếp tục nhất quán.

## Tài liệu

### Cập nhật 26/12/2026

- [E15 · Cấu trúc mã và tái lập kết quả](e15.md) · [Báo cáo tổng hợp](../reports/e15/README.md)
- [E14 · Tải trước và đổi nguồn](e14.md)
- [E13 · Đo hiệu năng trên thiết bị](e13.md)
- [E12b · Kết nối Telegram](e12b.md)

- [E12 · Âm báo, Telegram mô phỏng và lịch sử](e12.md) · [Phát lại trên 20 clip](../reports/e12/README.md)
- [E11e · Phát hành trên Cloudflare Pages](e11e.md) · [Website](https://canh-rung.pages.dev/)
- [E11d · Chạy trên trình duyệt](e11d.md) · [Kết quả WebGPU](../reports/e11d/README.md)
- [E11c · Xuất ONNX và đối chiếu với PyTorch](e11c.md) · [Kết quả 128 ảnh](../reports/e11c/README.md)
- [E11b · Phát video liên tục và cảnh báo hai cấp trên nền E9](e9.md)
- [E11a · So sánh cảnh báo theo thời gian](e11a.md)
- [E10 · Đánh giá tốc độ và cảnh báo trên video](e10.md)
- [Bảng tra kết quả và các tệp dùng cho báo cáo](../reports/README.md)
- [E8 · Chọn ngưỡng cảnh báo và kiểm tra tổng quát hóa trên D-Fire đã lọc](../reports/e8/README.md)
- [E7b · Đánh giá rủi ro hộp theo ngữ cảnh ảnh](../reports/e7b/README.md)
- [E6 · Học rủi ro cảnh báo theo ảnh](../reports/e6/README.md)
- [E7 · Dự báo lỗi từng hộp từ đặc trưng YOLO](../reports/e7/README.md)

### Lộ trình ban đầu và lịch sử thử nghiệm

- [Đề tài học máy](de-tai-hoc-may.md): nội dung chuyển đổi từ tài liệu Word, gồm lộ trình, dữ liệu, mô hình và cách đánh giá.
- [Chọn mô hình — bước 4](model-selection.md): quyết định baseline YOLO11n và phạm vi mô hình đề xuất YOLO + EDL.
- [Huấn luyện baseline — bước 5](training-baseline.md): cấu hình lần chạy đầu, kết quả validation/test và cách chạy đánh giá trên máy khác.
- [Huấn luyện YOLO11n + EDL — bước 5–6](training-edl.md): ba lần huấn luyện, lỗi đã sửa, kết quả validation/test so với baseline và bước tiếp theo. Mã tích hợp nằm trong `src/edl_model.py`, cấu hình tại `configs/edl_train.yaml`.
- [Đề xuất chọn mô hình YOLO và kỹ thuật uncertainty](de-xuat-mo-hinh-va-uncertainty.md): so sánh các phiên bản YOLO và các kỹ thuật ước lượng độ bất định trên D-Fire, phương án đề xuất và kế hoạch thí nghiệm.
- [Ghi chú và lỗi cần tránh khi dùng AI](ghi-chu-ai.md): các vấn đề đã phát hiện và mẫu ghi nhận lỗi mới.
- [Rủi ro kỹ thuật và cách kiểm chứng](cac-loi-co-the-gap-phai.md): rủi ro dự kiến khi tích hợp EDL, xử lý dữ liệu, huấn luyện và triển khai.

## Cập nhật tài liệu

Khi thay đổi hướng nghiên cứu, ghi rõ ngày cập nhật và phần bị ảnh hưởng. Khi AI mắc lỗi, lưu prompt/ngữ cảnh cần thiết, kết quả sai, cách sửa và cách kiểm chứng; không ghi thông tin suy đoán như sự thật.
