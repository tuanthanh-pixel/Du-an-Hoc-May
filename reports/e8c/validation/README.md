# E8c · Độ bất đồng theo lớp và confidence

Validation gồm 3274 ảnh và 2090 nhóm pHash. Đã kiểm tra lại quyết định D và E của E8b. Mục tiêu recall 90%.

D dùng ngữ cảnh, E thêm độ bất đồng chung. F thêm phân nhóm vào D. G bổ sung độ bất đồng chung vào F. H dùng hệ số riêng cho khói và lửa ở hai vùng confidence chia tại 0,25.

## Cảnh báo tự động

| Nhóm | Recall | Khói | Lửa | Báo giả | FPR | Đạt 90% |
|---|---:|---:|---:|---:|---:|---|
| D | 89.70% | 88.69% | 94.94% | 41 | 3.08% | Chưa |
| E | 89.60% | 88.57% | 94.83% | 51 | 3.83% | Chưa |
| F | 88.98% | 88.29% | 93.64% | 44 | 3.30% | Chưa |
| G | 89.50% | 88.52% | 94.29% | 54 | 4.05% | Chưa |
| H | 89.86% | 88.91% | 94.61% | 50 | 3.75% | Chưa |

## Chênh lệch theo điểm phần trăm và khoảng 95%

| Cặp | Giảm FPR | Thay đổi recall | Lượt hợp lệ |
|---|---:|---:|---:|
| H_vs_F | -0.4505 [-1.6079, +0.3317] | +0.8754 [-0.9206, +1.2328] | 907/1000 |
| H_vs_G | +0.3003 [-0.6290, +0.6226] | +0.3605 [-0.6856, +1.1366] | 907/1000 |
| G_vs_F | -0.7508 [-1.4702, +0.4506] | +0.5149 [-1.2626, +1.1476] | 907/1000 |
| H_vs_D | -0.6757 [-1.6347, +0.2793] | +0.1545 [-1.1473, +1.2912] | 907/1000 |

H chưa đạt recall 90%.
So sánh ở cùng mục tiêu hiệu chỉnh. Kiểm tra recall thực đạt của từng nhóm. Bootstrap theo nhóm pHash, hiệu chỉnh lại ngưỡng và giữ cố định hệ số.

## Conditional AUROC của điểm rủi ro hộp

| Vùng | Số cặp | F | G | H | H − F và khoảng 95% |
|---|---:|---:|---:|---:|---:|
| all | 147335 | 0.5444 | 0.5843 | 0.5838 | +0.0394 [+0.0172, +0.0581] |
| smoke | 45223 | 0.5194 | 0.5333 | 0.5365 | +0.0171 [-0.0201, +0.0438] |
| fire | 102112 | 0.5555 | 0.6068 | 0.6048 | +0.0493 [+0.0217, +0.0758] |
| low | 141881 | 0.5447 | 0.5858 | 0.5853 | +0.0406 [+0.0179, +0.0596] |
| display | 5454 | 0.5381 | 0.5451 | 0.5457 | +0.0075 [-0.0168, +0.0323] |

Các mô hình hộp F–H không dùng hình học vì bảng E8b thiếu tọa độ. Chỉ so sánh trực tiếp trong F–H.

## Ưu tiên kiểm tra

Trong 597 ảnh có ứng viên mà D chưa cảnh báo, 114 ảnh có hộp đúng. Xem 10% mỗi phần, làm tròn lên. Các ảnh này không cộng vào recall tự động.

| Điểm | Cần xem | Có hộp đúng | Ảnh nền | Ảnh dương thiếu hộp đúng |
|---|---:|---:|---:|---:|
| B | 62 | 39 | 21 | 2 |
| D | 62 | 36 | 22 | 4 |
| E | 62 | 32 | 27 | 3 |
| F | 62 | 37 | 22 | 3 |
| G | 62 | 35 | 25 | 2 |
| H | 62 | 32 | 29 | 1 |

Các giả thuyết xuất phát từ E8b trên cùng validation. Cần dữ liệu độc lập để xác nhận trước khi thay đổi demo.
