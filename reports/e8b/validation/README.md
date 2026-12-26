# E8b trên D-Fire validation

3274 ảnh, 2090 nhóm pHash. Mục tiêu recall 90%. Kết quả ngoài phần học, không dùng tập test.

| Nhóm | Recall | Khói | Lửa | Báo giả | FPR | Conditional AUROC |
|---|---:|---:|---:|---:|---:|---:|
| A | 90.01% | 88.40% | 95.04% | 85 | 6.38% | 0.5554 |
| B | 89.70% | 88.35% | 95.69% | 58 | 4.35% | 0.5605 |
| C | 89.60% | 88.29% | 95.47% | 58 | 4.35% | 0.5916 |
| D | 89.70% | 88.69% | 94.94% | 41 | 3.08% | 0.6283 |
| E | 89.60% | 88.57% | 94.83% | 51 | 3.83% | 0.6403 |

- B chưa đạt recall 90%.
- C chưa đạt recall 90%.
- D chưa đạt recall 90%.
- E chưa đạt recall 90%.

## Tín hiệu bất định

| Tín hiệu | Spearman với 1 − confidence | Conditional AUROC và khoảng 95% |
|---|---:|---:|
| score_std | -0.7045 | +0.5002 [+0.4653, +0.5426] |
| iou_spread | 0.3814 | +0.5641 [+0.5280, +0.5943] |
| missing | 0.2957 | +0.5388 [+0.5028, +0.5620] |
| u_only | 0.5779 | +0.5904 [+0.5499, +0.6230] |

## So sánh ghép cặp

| So sánh | Giảm FPR (điểm %) | Đổi recall (điểm %) | Tăng Conditional AUROC | Lượt bootstrap hợp lệ |
|---|---:|---:|---:|---:|
| C_vs_B | -0.0000 [-1.3335, +0.5967] | -0.1030 [-0.8043, +1.5499] | +0.0311 [-0.0003, +0.0579] | 907/1000 |
| E_vs_D | -0.7508 [-1.6379, +0.3594] | -0.1030 [-1.4816, +0.8855] | +0.0120 [+0.0013, +0.0211] | 907/1000 |
| B_vs_A | +2.0270 [-0.6930, +5.3019] | -0.3090 [-1.7544, +1.1464] | — | 865/1000 |
| E_vs_A | +2.5526 [+0.1829, +6.1494] | -0.4119 [-2.1313, +2.1580] | — | 865/1000 |

C so với B và E so với D đo phần tăng thêm khi dùng độ bất đồng. B so với A còn thay đổi tập hộp. Kiểm tra cả recall thực đạt và khoảng 95%. Khoảng chứa 0 chưa cho thấy khác biệt ổn định. Bootstrap theo nhóm pHash, giữ cố định hệ số và hiệu chỉnh lại ngưỡng trên từng mẫu khả thi.

## Đóng góp của độ bất đồng

Điểm chỉ dùng bất đồng chưa đạt mốc thăm dò 0,60 theo ước lượng điểm. Chênh lệch Conditional AUROC so với 1 − confidence là +0.0299 [-0.0157, +0.0728].
- C so với B cho thấy chưa có bằng chứng ổn định về thay đổi xếp hạng hộp sai. Về cảnh báo, ít nhất một nhóm chưa đạt recall 90%.
- E so với D cho thấy xếp hạng hộp sai tốt hơn. Về cảnh báo, ít nhất một nhóm chưa đạt recall 90%.

## Tốc độ

Thiết bị NVIDIA GeForce RTX 3050 Laptop GPU. Đo theo từng ảnh từ tiền xử lý đến ghép hộp, bỏ 10 ảnh đầu. Chưa gồm đọc ảnh, hồi quy và hiển thị.

- A đạt 65.26 FPS.
- ensemble đạt 24.40 FPS.
- Đỉnh bộ nhớ GPU do PyTorch cấp phát 74.3 MiB.
