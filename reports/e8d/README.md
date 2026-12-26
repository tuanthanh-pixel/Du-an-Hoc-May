# E8d · Đánh giá cảnh báo theo lớp

> Báo cáo lưu trữ. Lệnh thí nghiệm trong tài liệu này dùng mã trước E15 ở commit `8c60360`. [Xem hướng dẫn](../../docs/README.md).

**Giữ E8 cho demo.** E8 có ít báo giả nhất trong số các phương án đạt mục tiêu recall ảnh 90%. K có recall ảnh cao nhất và phù hợp để tham khảo khi ưu tiên hạn chế bỏ sót. L chưa cho thấy lợi ích bổ sung rõ ràng khi đưa độ bất đồng vào quyết định cảnh báo.

[Thiết kế](../../docs/model/alternative-methods.md#e8d) · [Báo cáo máy nhóm](validation/README.md) · [Chỉ số và bootstrap](validation/metrics.json) · [Bảng đối chiếu](validation_summary.csv) · [Các ảnh khác nhau giữa K và E8](K_vs_E8.csv)

## So sánh với E8 trên cùng validation

Các phương án sử dụng cùng 1.942 ảnh dương, 1.332 ảnh nền, 2.090 nhóm pHash và năm phần đánh giá. Mỗi phương án hiệu chỉnh ngưỡng riêng. Recall ảnh tính cảnh báo có ít nhất một hộp đúng từ confidence 0,01. Recall hiển thị yêu cầu có hộp đúng từ 0,25. Báo giả tính theo ảnh nền.

| Phương án | Recall ảnh | Ảnh dương phát hiện | Báo giả | FPR | Recall hiển thị |
|---|---:|---:|---:|---:|---:|
| [E8](../e8/README.md) | 90,73% | 1.762 | 31 | 2,33% | 85,99% |
| H · Đối chứng E8c | 89,86% | 1.745 | 50 | 3,75% | 84,35% |
| I · Ngữ cảnh theo lớp, ngưỡng chung | 89,65% | 1.741 | 29 | 2,18% | 84,45% |
| J · I thêm độ bất đồng | 89,70% | 1.742 | 38 | 2,85% | 84,29% |
| K · Điểm I, ngưỡng riêng | 92,58% | 1.798 | 64 | 4,80% | 85,89% |
| L · Điểm J, ngưỡng riêng | 92,33% | 1.793 | 73 | 5,48% | 85,84% |

K phát hiện 60 ảnh dương E8 bỏ sót và bỏ lỡ 24 ảnh E8 phát hiện. Trên 1.014 ảnh chỉ có khói, K phát hiện 882 ảnh và E8 phát hiện 857 ảnh. Không có mốc thời gian để kết luận phát hiện sớm hơn. K phát sinh 41 báo giả mới và loại 8 báo giả cũ. Nhóm pHash 19 đóng góp ròng 21 trong 33 báo giả tăng thêm.

**Khác biệt khi hiển thị.** E8 có 1.670 cảnh báo kèm hộp đúng hiển thị, K có 1.668. Trong 1.798 ảnh dương K phát hiện, 37 ảnh không hiện hộp nào và 93 ảnh chỉ hiện hộp sai dù có hộp đúng dưới 0,25. Trên toàn bộ ảnh, K có 74 cảnh báo không hiện hộp, gồm 29 ảnh nền. E8 có 18 cảnh báo không hiện hộp, gồm 3 ảnh nền.

## Điều gì tạo ra thay đổi?

- **Quy tắc ngưỡng**. Từ I sang K, giữ nguyên điểm, thêm ngưỡng riêng và ràng buộc theo lớp. Recall ảnh tăng 2,94 điểm phần trăm, khoảng 95% từ +2,33 đến +5,18. FPR tăng 2,63 điểm, khoảng từ +0,57 đến +8,00. Recall kích hoạt đúng lớp trên ảnh chỉ khói tăng 4,54 điểm. K đã khôi phục đúng lớp 53 trong [111 ảnh H chặn](validation/blocked_H.csv), bao gồm 35 ảnh chỉ khói.
- **Độ bất đồng**. So với K, L phát hiện ít hơn 5 ảnh dương và báo giả thêm 9 ảnh. Chênh lệch recall là −0,26 điểm phần trăm, khoảng 95% từ −0,62 đến +0,43. Chênh lệch FPR là +0,68 điểm, khoảng từ −1,25 đến +1,78. Cả hai khoảng chứa 0. Với ngưỡng chung, J so với I cũng tăng 9 báo giả và chỉ thêm 1 ảnh dương. Kết quả này liên quan đến cảnh báo ảnh. [E8c](../e8c/README.md) đánh giá riêng khả năng xếp hạng hộp sai.
- **Giới hạn**. Các cặp dùng ngưỡng riêng có 744/1.000 lượt bootstrap khả thi. Các khoảng trên có điều kiện theo các lượt này. Không có khoảng ghép cặp K với E8 trong gói. Validation đã dùng để đề xuất E8d nên cần dữ liệu độc lập trước khi triển khai.

## Kiểm tra nguồn dữ liệu

Đã xác minh bốn tệp của `runs/e8d/E8d_results.zip` và đối chiếu mã SHA-256 đầu vào với E8b, E8c. Đã kiểm tra thứ tự ảnh, nhóm, phần đánh giá, nhãn và quyết định theo ngưỡng. Tính lại các chỉ số chính từ [alerts.csv](validation/alerts.csv), bảng hộp E8b, [dự đoán E8](../e8/validation.csv) và tệp cục bộ `runs/uncertainty_analysis/e1_detection_details.csv`. Dùng khoảng bootstrap do máy nhóm tính. Không chạy lại huấn luyện hay mở tập test.

## Phân tích trước khi chạy đầy đủ

[Kết quả bước đầu](audit/README.md) · [111 ảnh bị H chặn](audit/blocked_H.csv) · [Quyết định từng ảnh](audit/alerts.csv) · [Chỉ số](audit/metrics.json)

### Phân tích lỗi của H

Trong 197 ảnh dương bị bỏ lỡ, 86 ảnh không có hộp đúng và 111 ảnh còn lại có hộp đúng nhưng bị H chặn. Có 35/111 ảnh mà hộp điểm cao nhất sai. Hai nhóm pHash 19 và 134 chiếm 47/111 ảnh. Không thể coi mỗi ảnh là một sự kiện cháy độc lập.

| Nhãn ảnh | H chặn | Có hộp đúng từ 0,25 | B_split khôi phục đúng lớp |
|---|---:|---:|---:|
| Chỉ khói | 88 | 18 | 35 |
| Chỉ lửa | 13 | 8 | 9 |
| Cả hai | 10 | 7 | 7 |
| Tổng | 111 | 33 | 51 |

### Đối chứng không học thêm

Chạy `python -m src.evaluate_e8d --audit` trên confidence trung bình đã lưu. So với B, B_split thêm ngưỡng riêng, các ràng buộc từng lớp và ưu tiên ảnh chỉ có khói. Chỉ hiệu chỉnh trên phần hiệu chỉnh của từng lượt.

| Phương án | Recall ảnh | Recall đúng lớp | Chỉ khói đúng lớp | Báo giả / 1.332 | FPR |
|---|---:|---:|---:|---:|---:|
| B | 89,70% | 89,55% | 832/1.014 | 58 | 4,35% |
| B_split | 92,38% | 92,12% | 881/1.014 | 82 | 6,16% |

B_split phát hiện thêm 52 ảnh dương theo tiêu chí ảnh, thêm 49 ảnh chỉ khói đúng lớp và tăng 24 báo giả so với B. So với H, B_split khôi phục đúng lớp 51 trong 111 ảnh bị chặn, bao gồm cả 33 ảnh có hộp đúng từ 0,25. B_split đồng thời mất 7 ảnh mà H đã cảnh báo có hộp đúng theo tiêu chí ảnh.

Đối chứng này chỉ thay đổi quy tắc ngưỡng. Dùng cặp L và K ở trên để đánh giá đóng góp của độ bất đồng.
