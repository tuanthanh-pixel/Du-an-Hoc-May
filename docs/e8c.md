# E8c · Đánh giá độ bất đồng theo lớp và confidence

> Thử nghiệm đã dừng. Các lệnh dưới đây dùng mã ở commit `8c60360` trước khi dọn E15. Xem [kết quả](../reports/e8c/README.md) và [cấu trúc hiện tại](e15.md).

## Chạy trên máy đã chạy E8b

Dùng môi trường Python và thư mục dự án của E8b. Giữ nguyên `runs/e8b/E8b_results.zip`. Chương trình chỉ đọc ba bảng validation trong ZIP, không tải trọng số, chạy YOLO hoặc đọc ảnh.

```powershell
git fetch origin
git switch experiment/e8c
python -m src.evaluate_e8c
```

**Gửi lại duy nhất `runs/e8c/E8c_results.zip`.** ZIP chứa `README.md`, `metrics.json`, `alerts.csv` và `boxes.csv`. Nếu có lỗi, gửi các dòng cuối của thông báo lỗi. Để giữ bản cũ khi chạy lại, truyền `--out runs/e8c_retry`.

Nếu ZIP nằm chỗ khác, dùng `--input "D:\thu_muc\E8b_results.zip"`. Mặc định chương trình tìm trong `runs/e8b/`, tiếp đến thư mục gốc rồi tới ba tệp đã giải nén ở `reports/e8b/validation/`. Có thể thêm `--audit` để chỉ thống kê điểm có sẵn, không học mô hình.

## Thiết kế đánh giá

Giữ nguyên năm phần pHash của E8b. Mỗi lượt dùng hai phần học hồi quy logistic, hai phần hiệu chỉnh ngưỡng và một phần đánh giá. Dùng lại các đặc trưng của hộp đứng đầu và ngữ cảnh ảnh. Đối chiếu điểm cùng quyết định D, E với kết quả gốc trước khi xuất báo cáo.

| Nhóm | Tín hiệu ảnh |
|---|---|
| D | Ngữ cảnh E8b |
| E | D và ba tín hiệu bất đồng dùng chung |
| F | D và chỉ báo confidence từ 0,25 riêng cho khói và lửa |
| G | F và ba tín hiệu bất đồng dùng chung |
| H | F và hệ số bất đồng riêng cho bốn nhóm lớp × vùng confidence |

So sánh chính là H với F để tách đóng góp của độ bất đồng. H với G cho biết giá trị của việc chia hệ số. Ba tín hiệu gồm độ lệch chuẩn confidence, độ phân tán vị trí và tỷ lệ mô hình bỏ sót. Các điểm đã học ở E8b chỉ dùng đối chiếu và xác định hàng đợi kiểm tra.

- **Cảnh báo**. Báo cáo FPR, recall thực đạt và từng lớp ở mục tiêu 90%, kèm ràng buộc recall có trọng số nhóm 92%. Bootstrap ghép cặp 1.000 lượt theo pHash, hiệu chỉnh lại ngưỡng, giữ cố định hệ số. Xem cả tỷ lệ lượt khả thi và khoảng 95%.
- **Hộp**. So sánh FP và TP cùng lớp, cùng phần và cùng khoảng confidence rộng 0,01. Tách riêng vùng hiển thị từ 0,25. Chỉ so F–H với nhau vì bảng CSV thiếu tọa độ dùng trong E8b.
- **Kiểm tra thủ công**. Giữ cố định các ảnh có ứng viên mà D chưa cảnh báo. Mỗi cách xếp hạng chọn 10% mỗi phần, làm tròn lên. Đếm ảnh có hộp đúng và ảnh nền trong cùng ngân sách. Không cộng ảnh cần xem vào recall tự động.

Các phân tích này mang tính thăm dò vì đã dùng validation để hình thành giả thuyết. Giữ nguyên E8 và tập test.
