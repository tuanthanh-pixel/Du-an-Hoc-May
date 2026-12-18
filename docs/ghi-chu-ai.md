# Ghi chú và lỗi cần tránh khi dùng AI

Tài liệu này ghi lại lỗi có bằng chứng trong quá trình làm việc, không suy diễn lỗi dựa trên thông tin chưa kiểm chứng.

## Nhật ký

### 2026-12-10 — Lỗi mã hóa khi trích xuất DOCX trên Windows

- **Vấn đề:** Lệnh trích xuất lần đầu bị `UnicodeEncodeError` khi in tiếng Việt ra console dùng mã hóa Windows-1252.
- **Nguyên nhân:** Đầu ra console không hỗ trợ toàn bộ ký tự tiếng Việt.
- **Cách xử lý:** Đặt `PYTHONIOENCODING=utf-8` rồi chạy lại.
- **Để tránh lặp lại:** Khi đọc/ghi tài liệu đa ngôn ngữ trong Python trên Windows, chỉ định UTF-8 rõ ràng cho I/O.

### Điểm cần kiểm chứng từ tài liệu nguồn

Bản Word có một số thông số để trống hoặc chưa hoàn chỉnh, ví dụ tọa độ bounding box, FPS mục tiêu và số lượt chạy MC-Dropout. Bản Markdown giữ nguyên các chỗ thiếu này; không tự điền giá trị nếu chưa có quyết định hoặc nguồn xác nhận.

### 2026-12-17 — Smoke test không bắt được mô hình không học

- **Ngữ cảnh:** Trước khi train EDL, AI chạy unit test của nhóm và một lần train thử 1 epoch với 1% ảnh.
- **Kết quả AI:** Kết luận đạt vì quy trình chạy hết không lỗi; run thật sau đó chạy 100 epoch (4,4 giờ) với mAP = 0.
- **Vì sao sai:** Bài thử chỉ kiểm tra code chạy được, không kiểm tra mô hình có học. Loss phân loại đứng yên ở 0,333 đã thấy được ngay trong lần thử nhỏ.
- **Cách sửa/kiểm chứng:** `src/run_edl.py` tự dừng nếu mAP@50 validation < 0,01 ở epoch 3.
- **Quy tắc để tránh lặp lại:** Smoke test phải kiểm tra loss giảm và có detection trên dữ liệu học được, không chỉ kiểm tra không lỗi.

### 2026-12-18 — Đánh giá EDL chỉ qua AUROC của vacuity

- **Ngữ cảnh:** Báo cáo AUROC vacuity 0,94–0,95 như điểm mạnh của EDL.
- **Vì sao cần thận trọng:** Với 2 lớp, vacuity = 1 − confidence − belief lớp còn lại; trên mô hình thử, tương quan với 1 − confidence là 0,9997. AUROC cao có thể chỉ phản ánh confidence.
- **Cách kiểm chứng:** So AUROC của vacuity với AUROC của 1 − confidence (EDL và baseline) trên validation.
- **Quy tắc để tránh lặp lại:** Luôn so chỉ số bất định với mốc đơn giản là chính confidence trước khi kết luận.

## Mẫu ghi lỗi mới

### YYYY-MM-DD — Tiêu đề ngắn

- **Ngữ cảnh:**
- **Kết quả AI:**
- **Vì sao sai:**
- **Cách sửa/kiểm chứng:**
- **Quy tắc để tránh lặp lại:**
