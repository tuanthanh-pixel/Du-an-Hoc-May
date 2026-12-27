# E8c · Độ bất đồng theo lớp và confidence

> Thí nghiệm đã dừng. Các lệnh cũ dùng mã tại `8c60360`. Các bảng chi tiết ghi đường dẫn tương đối từ `reports/e8c/` trong [bản lưu trước khi dọn](../../README.md).

**Giữ E8 cho cảnh báo tự động.** Độ bất đồng giúp xếp hạng hộp sai trên toàn bộ tập ứng viên. Chưa thấy lợi ích ổn định khi chia hệ số theo lớp và vùng confidence, giảm báo giả hay ưu tiên ảnh cần xem.

[Thiết kế](../../../docs/model/alternative-methods.md#e8c) · [Chỉ số và khoảng tin cậy](metrics.json) · Quyết định từng ảnh (`validation/alerts.csv`) · Điểm từng hộp (`validation/boxes.csv`)

## Cảnh báo trên validation

Cùng 3.274 ảnh, 2.090 nhóm pHash và năm phần đánh giá. Mục tiêu hiệu chỉnh là recall 90%. Các ngưỡng được chọn riêng, do đó recall thực đạt khác nhau.

| Phương án | Đúng / 1.942 ảnh dương | Recall | Báo giả / 1.332 ảnh nền | FPR |
|---|---:|---:|---:|---:|
| [E8 hiện tại](../../e8/README.md) | 1.762 | 90,73% | 31 | 2,33% |
| D · Ngữ cảnh ensemble | 1.742 | 89,70% | 41 | 3,08% |
| E · D thêm bất đồng chung | 1.740 | 89,60% | 51 | 3,83% |
| F · D thêm phân nhóm | 1.728 | 88,98% | 44 | 3,30% |
| G · F thêm bất đồng chung | 1.738 | 89,50% | 54 | 4,05% |
| H · F thêm bất đồng theo nhóm | 1.745 | 89,86% | 50 | 3,75% |

H thiếu 3 ảnh dương để đạt mốc 1.748. So với F, H phát hiện thêm 17 ảnh dương và tăng 6 báo giả. Khoảng 95% của thay đổi recall là −0,92 đến +1,23 điểm phần trăm, của thay đổi FPR là −0,33 đến +1,61 điểm. Có 907/1.000 lượt bootstrap hiệu chỉnh được ngưỡng. Riêng nhóm pHash 19 gồm 516 ảnh đóng góp ròng 8 trong 17 ảnh dương tăng thêm và 5 trong 6 báo giả tăng thêm.

**Vì sao H vẫn kém E8?** Trước ngưỡng cảnh báo, ensemble có hộp đúng ở 1.856 ảnh dương, nhiều hơn E8 21 ảnh. Ngưỡng H chặn 111 ảnh có hộp đúng, còn E8 chặn 73. Sau ngưỡng, H phát hiện được 43 ảnh mà E8 bỏ sót nhưng mất 60 ảnh E8 đã phát hiện. Đây là đối chiếu hai hệ thống, không tách được tác động riêng của bất định. Nếu nghiên cứu tiếp, ưu tiên phân tích các ảnh bị ngưỡng chặn, đặc biệt là khói sớm.

## Khả năng xếp hạng hộp sai

- **Đóng góp của độ bất đồng**. H so với F tăng Conditional AUROC từ 0,5444 lên 0,5838 trên 147.335 cặp. Mức tăng 0,0394 có khoảng 95% từ 0,0172 đến 0,0581. Riêng lửa tăng 0,0493, khoảng từ 0,0217 đến 0,0758. Riêng khói tăng 0,0171, khoảng từ −0,0201 đến +0,0438.
- **Đóng góp của việc chia hệ số**. H so với G thay đổi −0,0004, khoảng 95% từ −0,0075 đến +0,0056. G đã đạt 0,5843 khi dùng hệ số chung.
- **Vùng hiển thị**. Có 141.881/147.335 cặp dưới 0,25. Với 5.454 cặp từ 0,25 trở lên, H so với F chỉ tăng 0,0075, khoảng từ −0,0168 đến +0,0323. Không so trực tiếp AUROC này với E7b hoặc E8b-D/E vì F–H thiếu đặc trưng hình học.

## Kiểm tra dữ liệu

Đã xác minh bốn tệp trong `runs/archive/e8c/E8c_results.zip`, mã SHA-256 của ba đầu vào và đối chiếu định danh checkpoint với E8b. Toàn bộ 28.584 hộp khớp bảng E8b. Tính lại từ CSV cho kết quả trùng về số báo giả, recall, lựa chọn kiểm tra và Conditional AUROC từng vùng. Khoảng bootstrap lấy từ báo cáo máy nhóm. Kết quả mang tính thăm dò vì E8c được đề xuất sau khi xem E8b trên cùng validation. Không mở lại tập test.

## Phân tích ban đầu từ E8b

Tái hiện phần thống kê D và E bằng `python -m src.evaluate_e8c --audit`. Gói hiện ở `runs/archive/e8b/E8b_results.zip`. Khi chạy lại mã cũ, sao chép gói vào `runs/e8b/` trong thư mục làm việc của commit đó.

Phân nhóm theo lớp dự đoán có confidence cao nhất trên từng ảnh có ứng viên. Ảnh nền không có ứng viên không thuộc bảng này.

| Lớp dự đoán | Confidence | Tổng ảnh | Ảnh nền | D báo giả | E báo giả |
|---|---|---:|---:|---:|---:|
| Khói | Dưới 0,25 | 511 | 400 | 2 | 9 |
| Khói | Từ 0,25 | 1.440 | 32 | 27 | 27 |
| Lửa | Dưới 0,25 | 48 | 38 | 0 | 0 |
| Lửa | Từ 0,25 | 410 | 26 | 12 | 15 |

Mức tăng ròng 10 báo giả từ D sang E gồm 7 ở nhóm khói điểm thấp và 3 ở nhóm lửa điểm cao. Nhóm lửa dưới 0,25 chỉ có 48 ảnh, cần thận trọng khi diễn giải hệ số riêng.

## Ưu tiên ảnh cần xem

D bỏ qua 597 ảnh có ứng viên, gồm 114 ảnh có ít nhất một hộp đúng. Chọn 10% điểm cao nhất trong từng phần đánh giá, làm tròn lên. Sáu phương án đều dùng cùng tập ảnh và cùng ngân sách.

| Điểm xếp hạng | Số ảnh xem | Có hộp đúng | Ảnh nền | Ảnh dương thiếu hộp đúng |
|---|---:|---:|---:|---:|
| B · Confidence trung bình | 62 | 39 | 21 | 2 |
| D · Ngữ cảnh | 62 | 36 | 22 | 4 |
| E · Ngữ cảnh và bất đồng chung | 62 | 32 | 27 | 3 |
| F · Ngữ cảnh và phân nhóm | 62 | 37 | 22 | 3 |
| G · Bất đồng chung | 62 | 35 | 25 | 2 |
| H · Bất đồng theo nhóm | 62 | 32 | 29 | 1 |

Ở ngân sách này, B chọn được nhiều ảnh có hộp đúng nhất, hơn H 7 ảnh. Kết quả mô phỏng chưa cho biết người xem sẽ xử lý đúng bao nhiêu ảnh và không làm thay đổi recall tự động.
