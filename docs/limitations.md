# Giới hạn và cách kiểm chứng

## Giới hạn của kết quả

| Rủi ro | Bằng chứng hiện có | Cách kiểm chứng tiếp |
|---|---|---|
| Dữ liệu gần trùng | [D-Fire](../reports/e8/README.md) còn 1.963 ảnh test sau lọc pHash. Một số checkpoint đã từng được đo trên tập gốc. | Tách tập mới theo camera, địa điểm và sự kiện. Giữ mọi khung hình liên quan trong cùng tập. |
| Bỏ sót | E8 bỏ sót 52 ảnh dương, một nửa thiếu hộp đúng, một nửa bị chặn bởi ngưỡng. Riêng ảnh chỉ có lửa đạt 92/106. | Phân tích theo kích thước, khoảng cách, ánh sáng, khói mỏng và lớp. Báo cáo cả recall có hộp hiển thị. |
| Lợi ích riêng của EDL | [Mức tăng AUROC khi thêm u](model/uncertainty.md) có khoảng tin cậy chứa 0. Bản bỏ u vẫn dùng mạng được huấn luyện với Beta. | Lặp lại nhiều seed và đối chiếu với nhánh BCE, dùng cùng ảnh, cùng cách ghép hộp và bootstrap theo nhóm. |
| Báo giả và phát hiện sớm | [20 clip](../reports/web/e13/README.md) chỉ có 106,39 giây nền. 12 clip dương đều đã có khói hoặc lửa ngay từ đầu. Ba clip chưa rõ nhãn. | Thu thêm video nền dài có sương, bụi, mây và video có mốc khởi phát được xác minh. Đo số đợt giả mỗi giờ cùng recall sự kiện và độ trễ. |
| Thiết bị và mạng | Hai phiên WASM và WebGPU dùng thiết bị và đoạn phát khác nhau. API phản hồi chưa cho biết lúc điện thoại hiển thị tin. | Phát cùng video, ghi rõ thiết bị, tách lần tải đầu, p50, p95 và thời điểm người nhận thấy tin. |

## Rủi ro khi vận hành

- Website công khai phục vụ tệp khi máy triển khai tắt. AI hoạt động trong thẻ có nguồn video. Đóng thẻ sẽ dừng giám sát và có thể hủy tin đang chờ. [Telegram](deployment/telegram.md) có giới hạn gửi chung, không bảo đảm mọi sự kiện đều đến điện thoại.
- Kết quả khớp trên [128 ảnh RGB](../reports/web/e11d/README.md) đo tính nhất quán giữa hai môi trường. Khi thay thư viện, kiểm tra lại ảnh có hồ sơ màu ICC và các mẫu gần ngưỡng.
- Khi thay Ultralytics, kiểm tra validator đọc đúng kênh Beta, thử loss với batch có và không có hộp, kiểm tra lưu và nạp lại checkpoint. Chỉ bật `RUN_EDL_INTEGRATION=1` trên máy đủ tài nguyên. Lưu checkpoint và tiến độ khi huấn luyện dài.
- Đây là bản thử nghiệm hỗ trợ quan sát. Xác minh cảnh báo và duy trì kênh giám sát riêng khi cần vận hành thực tế.

Xem [báo cáo E15](../reports/e15/README.md) để đối chiếu số liệu. Nhật ký rủi ro ban đầu có thể đọc bằng `git show 6cead5c:docs/cac-loi-co-the-gap-phai.md`.
