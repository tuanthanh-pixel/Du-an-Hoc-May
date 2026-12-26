# E8d · Cảnh báo riêng cho khói và lửa

> Thử nghiệm đã dừng. Các lệnh dưới đây dùng mã ở commit `8c60360` trước khi dọn E15. Xem [kết quả](../reports/e8d/README.md) và [cấu trúc hiện tại](e15.md).

## Chạy trên máy nhóm

Từ thư mục dự án đã chạy E8c, dùng lại môi trường Python cũ. Giữ hai tệp `runs/e8b/E8b_results.zip` và `runs/e8c/E8c_results.zip`. Chương trình cũng tìm ZIP trong `runs/` và thư mục gốc. Phần E8b có thể dùng bảng sẵn có trong `reports/e8b/validation/`. Không cần GPU, ảnh hay suy luận YOLO.

```powershell
git fetch origin
git switch experiment/e8d
python -m src.evaluate_e8d
```

**Chỉ gửi lại `runs/e8d/E8d_results.zip`.** Gói chứa báo cáo, chỉ số, quyết định từng ảnh và danh sách ảnh có hộp đúng bị H chặn. Giữ ZIP ngoài Git.

- Chỉ định tệp ở nơi khác bằng `--e8b "D:\E8b_results.zip" --e8c "D:\E8c_results.zip"`.
- Nếu cần chạy lại, thêm `--out runs/e8d_retry` để giữ bản cũ.
- `--audit` chỉ tính B và B_split từ confidence có sẵn, không huấn luyện hoặc bootstrap. Không dùng chế độ này cho lượt đánh giá đầy đủ.

## Đối chứng

| Nhóm | Điểm | Ngưỡng |
|---|---|---|
| B | Confidence cao nhất của từng lớp sau ghép | Chung |
| B_split | Như B | Riêng |
| H | Cổng ảnh E8c | Chung |
| I, K | Hồi quy ngữ cảnh theo lớp | I chung, K riêng |
| J, L | Như I, K và thêm bất đồng theo lớp | J chung, L riêng |

Mỗi lớp có một hồi quy dự đoán khả năng có ít nhất một hộp đúng của lớp đó. Đầu vào gồm hai điểm cao nhất cùng lớp, điểm cao nhất khác lớp, chỉ báo hiển thị và số hộp của từng lớp. J và L thêm độ lệch chuẩn confidence, độ phân tán IoU và tỷ lệ bỏ sót của hộp đầu mỗi lớp. Mô hình chỉ tính điểm cho lớp có ứng viên. Các điểm đã học từ E8c chỉ dùng đối chiếu. B và H phải tái hiện quyết định gốc.

Giữ năm phần pHash. Mỗi lượt dùng hai phần học, hai phần hiệu chỉnh và một phần đánh giá. Ngưỡng chung dùng recall ảnh 90% và recall theo trọng số nhóm 92% như E8. Ngưỡng riêng áp dụng cả hai ràng buộc cho từng lớp và thêm recall có trọng số 90% trên ảnh chỉ có khói. Trọng số mỗi ảnh bằng nghịch đảo căn bậc hai kích thước nhóm. Nếu quyết định hợp hai lớp chưa đạt mục tiêu ảnh trên hiệu chỉnh, bổ sung ngưỡng chung. Không hạ mục tiêu khi bất khả thi.

## Đọc báo cáo

- L so với K đo đóng góp riêng của bất đồng. L so với J đo ảnh hưởng của ngưỡng riêng và ràng buộc bổ sung. L so với H đo thay đổi toàn hệ thống.
- Recall ảnh đòi hỏi ảnh cảnh báo có hộp đúng. Recall đúng lớp đòi hỏi ít nhất một lớp kích hoạt có hộp đúng tương ứng. Xem cả hai cùng FPR và recall ảnh chỉ khói. Ảnh chỉ khói là nhóm đánh giá riêng, chưa đo được thời gian phát hiện sớm.
- Bootstrap ghép cặp 1.000 lượt theo nhóm pHash trong mỗi phần, cố định hệ số và hiệu chỉnh lại ngưỡng. Các khoảng 95% chỉ tính trên lượt khả thi cho cả hai phương án. Đọc số lượt hợp lệ trước khi diễn giải. Validation đã dùng hình thành giả thuyết, cần xác nhận bằng dữ liệu độc lập.
