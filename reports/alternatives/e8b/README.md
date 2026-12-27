# E8b · Deep Ensemble trên D-Fire

> Thí nghiệm đã dừng. Các lệnh cũ dùng mã tại `8c60360`. Các bảng chi tiết ghi đường dẫn tương đối từ `reports/e8b/` trong [bản lưu trước khi dọn](../../README.md).

Mục tiêu là đo xem độ bất đồng giữa ba YOLO11n chuẩn có giúp nhận biết hộp sai và giảm báo giả sau khi đã biết confidence trung bình hay không. Giữ nguyên demo E8. Chỉ dùng train và validation.

[Thiết kế và kết quả E8b](../../../docs/model/alternative-methods.md#e8b)

## Kết quả đã kiểm tra

Kết quả A–E trên RTX 3050 dùng ba checkpoint chuẩn. Hai seed 0 và 1 được dùng lại từ E1b. Cả ba mã SHA-256 khớp [metrics.json](metrics.json). Đã đối chiếu 3.274 ảnh, 2.090 nhóm pHash, năm phần đánh giá với [E8](../../e8/validation.csv) và tính lại từ CSV số báo giả, recall, Conditional AUROC toàn bộ và ở vùng hiển thị. Khoảng tin cậy lấy từ báo cáo trên máy GPU.

**Khuyến nghị giữ E8 cho cảnh báo.** Trên cùng validation, E8 phát hiện đúng 1.762/1.942 ảnh dương (90,73%) với 31/1.332 ảnh nền báo giả (2,33%). D có ít báo giả nhất trong các ensemble (41) nhưng chỉ đạt recall 89,70%. E có 51 báo giả và recall 89,60%. Tốc độ suy luận của ba YOLO11n giảm từ 65,26 FPS của A xuống 24,40 FPS trên cùng RTX 3050. Đây là so sánh hệ thống ở các ngưỡng đã hiệu chỉnh riêng.

### Đóng góp của độ bất đồng

- Khi thêm độ bất đồng vào ngữ cảnh (D → E), Conditional AUROC tăng từ 0,6283 lên 0,6403 trên 147.335 cặp. Chênh lệch +0,0120 có khoảng 95% từ +0,0013 đến +0,0211. Riêng lớp khói, khoảng chênh lệch còn chứa 0.
- Trên 5.454 cặp có confidence từ 0,25, D → E giảm từ 0,6258 xuống 0,6058. Khoảng 95% của chênh lệch là −0,0390 đến −0,0043. Đây là phân tích nhóm, cần kiểm chứng trên dữ liệu độc lập.
- Điểm chỉ dùng ba tín hiệu bất đồng đạt 0,5904 với khoảng 95% từ 0,5499 đến 0,6230. Tương quan Spearman với 1 − confidence là 0,5779. So với B, chênh lệch +0,0299 có khoảng 95% từ −0,0157 đến +0,0728. Chưa đủ bằng chứng về lợi ích ổn định khi dùng riêng.
- Từ D sang E, 11 ảnh nền phát sinh báo giả và 1 ảnh hết báo giả. E phát hiện thêm 15 ảnh dương có hộp đúng nhưng bỏ lỡ 17 ảnh D đã phát hiện. Mức tăng FPR quan sát được là 0,75 điểm phần trăm, khoảng 95% từ −0,36 đến +1,64. C và B đều có 58 báo giả.

Điểm hộp và cổng cảnh báo ảnh được học riêng. Tăng khả năng xếp hạng hộp sai không bảo đảm giảm báo giả theo ảnh. Cần dữ liệu mới để xác nhận trước khi đổi mô hình.

### Dữ liệu đối chiếu

[Lượt A cục bộ](baseline_metrics.json) đạt Conditional AUROC 0,5531 trên GTX 1650. Lượt A cùng máy với B–E đạt 0,5554 và có 3.274 quyết định khớp cột `baseline_alert` của E8. Dùng lượt sau để so sánh A–E. Tra `image_id` trong bảng hộp ensemble (`validation/ensemble_boxes.csv`) hoặc bảng hộp A (`validation/A_boxes.csv`) theo chỉ số dòng từ 0 trong bảng cảnh báo (`validation/alerts.csv`). Checkpoint trả về vẫn nằm trong `runs/archive/e8b/E8b_results.zip`, tách biệt với lượt cục bộ chạy dở.

## Đối chứng

| Nhóm | Bộ phát hiện | Tín hiệu cho quyết định |
|---|---|---|
| A | Seed 3407 | Confidence |
| B | Ba seed | Confidence trung bình |
| C | Như B | B và ba tín hiệu bất đồng |
| D | Như B | B và ngữ cảnh ảnh, thêm ngữ cảnh E7b khi chấm điểm hộp |
| E | Như B | D và ba tín hiệu bất đồng |

B–E dùng chung hộp và nhãn. Ghép theo confidence giảm dần, cùng lớp, IoU ≥ 0,5 với hộp dẫn đầu. Mỗi mô hình góp tối đa một hộp. Tọa độ lấy trung bình có trọng số confidence. Confidence chia đều cho ba mô hình, gán 0 cho mô hình bỏ sót. NMS từng mô hình ở confidence 0,001 và IoU 0,7. Giữ hộp sau ghép từ 0,01 và ghép lại với nhãn thật ở IoU ≥ 0,5.

- `score_std` đo độ lệch chuẩn confidence của các mô hình có phát hiện.
- `iou_spread` bằng 1 trừ IoU trung bình từng cặp. Nếu chỉ có một phiếu, cả hai độ phân tán bằng 0.
- `missing` là tỷ lệ mô hình không phát hiện. `u_only` là hồi quy logistic dự đoán FP từ riêng ba tín hiệu.

## Tiêu chí đọc kết quả

So sánh C với B và E với D. Đối chiếu B với A để đo ảnh hưởng của ghép hộp và lấy trung bình. Xem riêng khói, lửa và vùng hiển thị từ 0,25. Conditional AUROC ghép cặp FP/TP cùng lớp, cùng phần đánh giá và cùng khoảng confidence rộng 0,01. Mốc thăm dò cho `u_only` là 0,60.

Chia 5 phần theo pHash như E8. Mỗi lượt dùng 2 phần học, 2 phần hiệu chỉnh, 1 phần đánh giá. Hồi quy ảnh dùng hộp có điểm cao nhất, thêm ngữ cảnh ở D/E. Hồi quy hộp ở D/E dùng ảnh dương và nhân xác suất đúng với xác suất ảnh dương. Ảnh không có hộp đúng vẫn tính vào mẫu số recall.

Mục tiêu hiệu chỉnh là recall 90% và recall có trọng số nhóm 92%. Báo cáo recall thực đạt, FPR và chênh lệch ghép cặp với 1.000 lượt bootstrap theo nhóm. Chỉ xem giảm FPR là có lợi khi giữ được recall và khoảng 95% ủng hộ mức giảm. Nếu recall khác nhau, đây là so sánh cùng mục tiêu hiệu chỉnh. Cần dữ liệu độc lập để xác nhận vì validation từng dùng chọn checkpoint.

## Cấu hình

Ultralytics 8.4.239, 640 px, batch 11, tối đa 100 epoch và patience 10. Seed 3407 dùng RTX 3050. Lượt chạy thử seed 0 trên GTX 1650 đã dừng sau một epoch hoàn chỉnh và không dùng trong đánh giá. Các lượt mới khởi tạo độc lập từ `yolo11n.pt`. Ở commit `8c60360`, chương trình dùng `runs/e8b/seed*/weights/last.pt` và bỏ qua seed đã có `complete.json`.

Lệnh bên dưới dùng cấu trúc cũ. Nếu cần chạy lại mã lịch sử, dùng bản sao riêng của `runs/archive/e8b/` tại `runs/e8b/` trong thư mục làm việc của commit cũ.

Tính lại từ cache bằng `python -m src.evaluate_ensemble --out runs/e8b/recheck`. Thêm `--single` để chỉ chạy A. Khi thay đổi dữ liệu hoặc cách ghép hộp, tạo lại cache `runs/e8b/single.npz` và `runs/e8b/ensemble.npz` trước khi so sánh.
