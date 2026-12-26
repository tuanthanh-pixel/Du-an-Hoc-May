# E8e · MC-Dropout trên D-Fire validation

> Báo cáo lưu trữ. Lệnh thí nghiệm trong tài liệu này dùng mã trước E15 ở commit `8c60360`. [Xem hướng dẫn](../../docs/README.md).

**Dừng thử nghiệm MC-Dropout và giữ E8.** Cấu hình chính dùng 10 mẫu và chính sách E. Cả năm lượt hiệu chỉnh đều tìm được ngưỡng, nhưng E8e phát hiện đúng ít hơn 50 ảnh và báo giả nhiều hơn 40 ảnh so với E8. [Tiêu chí đã chốt](../../docs/model/alternative-methods.md#e8e) yêu cầu ít nhất 1.762 ảnh đúng, tối đa 31 báo giả và cải thiện ít nhất một trong hai chỉ số.

## Cảnh báo theo ảnh

Hai lần đánh giá dùng cùng 3.274 ảnh, 2.090 nhóm pHash và năm phần validation. Mỗi lượt dùng hai phần học hồi quy, hai phần chọn ngưỡng và một phần đánh giá. Recall yêu cầu ảnh dương được cảnh báo và có ít nhất một hộp đúng với confidence ≥ 0,01. FPR là tỷ lệ ảnh nền bị cảnh báo.

| Cấu hình | Đúng / 1.942 | Recall | Chỉ khói / 1.014 | Báo giả / 1.332 | FPR | Recall có hộp đúng ≥ 0,25 |
|---|---:|---:|---:|---:|---:|---:|
| [E8](../e8/README.md) | 1.762 | 90,73% | 857 (84,52%) | 31 | 2,33% | 85,99% |
| 10 mẫu D, confidence và ngữ cảnh | 1.733 | 89,24% | 826 (81,46%) | 81 | 6,08% | 83,26% |
| 10 mẫu E, thêm bất định vào D | 1.712 | 88,16% | 805 (79,39%) | 71 | 5,33% | 82,39% |

- So với E8, E8e mất 94 ảnh từng phát hiện đúng và phát hiện thêm 44 ảnh. Riêng ảnh chỉ khói mất 84 và thêm 32, chênh lệch ròng −52 ảnh. Ảnh chỉ lửa không đổi về tổng số, ảnh có cả hai lớp tăng 2. Trong nhóm nền, E8e loại được 14 báo giả cũ và phát sinh 54 báo giả mới.
- Trong 230 ảnh dương E8e chưa phát hiện đúng, 105 ảnh thiếu hộp đúng và 125 ảnh có hộp đúng nhưng điểm cảnh báo dưới ngưỡng. Có 36 ảnh được cảnh báo dù thiếu hộp đúng, giải thích chênh lệch giữa tỷ lệ ảnh dương có cảnh báo (90,01%) và recall thực (88,16%).
- Với chính sách E, 5 mẫu đạt 88,41% recall và 79 báo giả. 20 mẫu đạt 88,52% và 78 báo giả. Hai cấu hình này chỉ dùng để đánh giá độ nhạy.

## Đóng góp của bất định

Trên cùng dự đoán 10 mẫu, so sánh hộp sai với hộp đúng cùng lớp, cùng phần đánh giá và cùng khoảng confidence rộng 0,01. Conditional AUROC đo tần suất hộp sai nhận điểm rủi ro cao hơn, tính nửa điểm khi hòa.

| Tập hộp | Số cặp | D | E | E − D và khoảng 95% |
|---|---:|---:|---:|---:|
| Tất cả | 144.528 | 0,6314 | 0,6424 | +0,0110 [+0,0028, +0,0186] |
| Khói | 41.381 | 0,5598 | 0,5766 | +0,0168 [+0,0067, +0,0272] |
| Lửa | 103.147 | 0,6602 | 0,6688 | +0,0087 [−0,0021, +0,0186] |
| Confidence ≥ 0,25 | 6.246 | 0,6254 | 0,6223 | −0,0030 [−0,0206, +0,0144] |

Điểm học từ riêng ba tín hiệu bất định đạt 0,5735 và có tương quan Spearman 0,8455 với 1 − confidence. Độ phân tán vị trí hộp theo IoU đạt 0,5741 với tương quan 0,2764. Bất định bổ sung thông tin cho việc xếp hạng rủi ro trên toàn bộ hộp. Với nhóm hộp hiển thị, chưa thấy lợi ích rõ.

Ở mức ảnh, thêm bất định vào D giảm 10 báo giả nhưng mất 21 ảnh phát hiện đúng. FPR giảm 0,751 điểm phần trăm (khoảng 95% từ −0,300 đến +1,084), recall thay đổi −1,081 điểm (từ −1,719 đến +0,499). Bootstrap ghép cặp theo nhóm giữ cố định hệ số và chọn lại ngưỡng, chỉ 770/1.000 lượt có kết quả hợp lệ cho so sánh cảnh báo. Cả hai khoảng đều chứa 0. Các khoảng này so sánh E với D trong E8e. So sánh E8e với E8 dùng số đếm quan sát trên validation.

## Điều kiện chạy và nguồn số liệu

YOLO11n 640 px, seed 3407, batch 11, fine-tune 20 epoch trong khoảng 51 phút trên RTX 3050 Laptop. `DropoutTrainer` (xem [mã trước E15](../../docs/README.md)) chèn sáu lớp Dropout2d với p = 0,1 vào đầu phát hiện, độc lập với trường dropout mặc định trong YAML. Chỉ có một lượt fine-tune nên chưa tách được tác động của việc học thêm và Dropout khi so với baseline.

Trong cùng quy trình đánh giá, baseline đạt mAP50–95 0,3960 và 72,71 FPS. Checkpoint sau fine-tune khi tắt Dropout đạt 0,3869 và 72,66 FPS. Với 10 mẫu đạt 0,3812 và 37,13 FPS. Tốc độ tính từ tiền xử lý đến chọn hộp, chưa gồm đọc ảnh và hiển thị. Không sử dụng test cho E8e.

- [Kết quả gốc](validation/README.md), [metrics và khoảng tin cậy](validation/metrics.json), [cấu hình](validation/train/args.yaml), [lịch sử huấn luyện](validation/train/results.csv).
- [Cảnh báo E8](../e8/validation.csv), [cảnh báo E8e](validation/alerts.csv), [206 ảnh thay đổi kết quả](mc10_vs_E8.csv), [hộp khi tắt Dropout](validation/off_boxes.csv), [hộp 10 mẫu](validation/mc10_boxes.csv). Cột image_id đánh số từ 0 theo thứ tự dòng dữ liệu trong alerts.csv.
- Đã kiểm tra CRC gói, SHA-256 của hai checkpoint, nhóm ảnh, ngưỡng, số ảnh đúng và báo giả. Tính lại Conditional AUROC toàn bộ và nhóm hiển thị từ CSV cho kết quả khớp JSON. Khoảng tin cậy lấy từ lần chạy của nhóm. Giữ checkpoint trong `runs/E8e_results.zip`.
