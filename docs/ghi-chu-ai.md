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

## Mẫu ghi lỗi mới

### YYYY-MM-DD — Tiêu đề ngắn

- **Ngữ cảnh:**
- **Kết quả AI:**
- **Vì sao sai:**
- **Cách sửa/kiểm chứng:**
- **Quy tắc để tránh lặp lại:**
