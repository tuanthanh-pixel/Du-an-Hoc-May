# Tài liệu dự án

Thư mục này lưu mô tả đề tài, ghi chú kỹ thuật và các lỗi/điểm cần kiểm tra để những lần làm việc sau có thể tiếp tục nhất quán.

## Tài liệu

- [Đề tài học máy](de-tai-hoc-may.md): nội dung chuyển đổi từ tài liệu Word, gồm lộ trình, dữ liệu, mô hình và cách đánh giá.
- [Chọn mô hình — bước 4](model-selection.md): quyết định baseline YOLO11n và phạm vi mô hình đề xuất YOLO + EDL.
- [Huấn luyện baseline — bước 5](training-baseline.md): cấu hình lần chạy đầu, kết quả validation/test và cách chạy đánh giá trên máy khác.
- [Huấn luyện YOLO11n + EDL — bước 5–6](training-edl.md): ba lần huấn luyện, lỗi đã sửa, kết quả validation/test so với baseline và bước tiếp theo. Mã tích hợp nằm trong `src/edl_model.py`, cấu hình tại `configs/edl_train.yaml`.
- [Đề xuất chọn mô hình YOLO và kỹ thuật uncertainty](de-xuat-mo-hinh-va-uncertainty.md): so sánh các phiên bản YOLO và các kỹ thuật ước lượng độ bất định trên D-Fire, phương án đề xuất và kế hoạch thí nghiệm.
- [Ghi chú và lỗi cần tránh khi dùng AI](ghi-chu-ai.md): các vấn đề đã phát hiện và mẫu ghi nhận lỗi mới.
- [Rủi ro kỹ thuật và cách kiểm chứng](cac-loi-co-the-gap-phai.md): rủi ro dự kiến khi tích hợp EDL, xử lý dữ liệu, huấn luyện và triển khai.

## Cập nhật tài liệu

Khi thay đổi hướng nghiên cứu, ghi rõ ngày cập nhật và phần bị ảnh hưởng. Khi AI mắc lỗi, lưu prompt/ngữ cảnh cần thiết, kết quả sai, cách sửa và cách kiểm chứng; không ghi thông tin suy đoán như sự thật.
