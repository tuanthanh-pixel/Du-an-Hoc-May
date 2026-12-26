# E8d · Cảnh báo theo lớp

Validation gồm 3274 ảnh, 2090 nhóm pHash. Ngưỡng được hiệu chỉnh ngoài phần đánh giá, mục tiêu recall 90%.

H chặn 111 ảnh có hộp đúng. Trong đó có 88 ảnh chỉ có khói, 13 ảnh chỉ có lửa và 10 ảnh có cả hai. 33 ảnh có hộp đúng đạt confidence từ 0,25.

B dùng confidence trung bình. B_split thêm ngưỡng riêng và ràng buộc theo lớp.
H là đối chứng E8c. I và J dùng điểm ngữ cảnh theo lớp với ngưỡng chung. K và L dùng lại lần lượt điểm I và J với ngưỡng riêng. J và L có thêm độ bất đồng.

| Nhóm | Recall ảnh | Báo giả | FPR | Đúng lớp | Chỉ khói | Khói | Lửa |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 89.70% | 58 | 4.35% | 89.55% | 82.05% | 86.01% | 91.92% |
| B_split | 92.38% | 82 | 6.16% | 92.12% | 86.88% | 89.71% | 91.81% |
| H | 89.86% | 50 | 3.75% | — | — | — | — |
| I | 89.65% | 29 | 2.18% | 89.60% | 82.45% | 85.50% | 90.52% |
| J | 89.70% | 38 | 2.85% | 89.65% | 82.35% | 85.56% | 91.06% |
| K | 92.58% | 64 | 4.80% | 92.38% | 86.98% | 89.65% | 92.67% |
| L | 92.33% | 73 | 5.48% | 92.17% | 86.59% | 89.43% | 92.35% |

Recall ảnh dùng tiêu chí E8. Bốn cột cuối yêu cầu lớp kích hoạt có hộp đúng. H chỉ quyết định ở cấp ảnh. Ảnh chỉ có khói không cung cấp thời điểm khói xuất hiện.

## Chênh lệch theo điểm phần trăm và khoảng 95%

| Cặp | Giảm FPR | Đổi recall ảnh | Đổi recall chỉ khói | Lượt hợp lệ |
|---|---:|---:|---:|---:|
| L_vs_K | -0.676 [-1.783, +1.251] | -0.257 [-0.618, +0.426] | -0.394 [-0.905, +0.751] | 744/1000 |
| L_vs_J | -2.628 [-7.520, -0.622] | +2.626 [+1.931, +5.128] | +4.241 [+2.908, +9.049] | 744/1000 |
| K_vs_I | -2.628 [-7.997, -0.569] | +2.935 [+2.325, +5.184] | +4.536 [+3.536, +9.340] | 744/1000 |
| J_vs_I | -0.676 [-1.420, +0.457] | +0.051 [-0.747, +1.126] | -0.099 [-1.310, +2.112] | 907/1000 |
| L_vs_H | -1.727 [-6.728, -0.284] | +2.472 [+1.895, +5.614] | — | 744/1000 |
| B_split_vs_B | -1.802 [-6.789, -0.735] | +2.678 [+2.001, +4.975] | +4.832 [+3.449, +8.946] | 744/1000 |

L so với K đo đóng góp của độ bất đồng. L so với J đo ảnh hưởng của quy tắc ngưỡng theo lớp. Bootstrap ghép cặp theo pHash, giữ hệ số cố định và hiệu chỉnh lại ngưỡng. Kiểm tra recall thực đạt và tỷ lệ lượt khả thi trước khi kết luận.

## Các ảnh thay đổi so với H

| Nhóm | Khôi phục có hộp đúng lớp | Mất so với H | Chỉ lớp khác kích hoạt |
|---|---:|---:|---:|
| B | 29 | 35 | 3 |
| B_split | 51 | 7 | 5 |
| I | 18 | 23 | 1 |
| J | 18 | 22 | 1 |
| K | 53 | 4 | 4 |
| L | 50 | 5 | 3 |

Đối chiếu với H dùng tiêu chí đúng lớp chặt hơn cho phương án mới. Đây là kết quả thăm dò trên validation đã dùng để đề xuất E8d.
