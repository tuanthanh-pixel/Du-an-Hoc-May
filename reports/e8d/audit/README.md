# E8d · Kiểm tra ngưỡng confidence

Validation gồm 3274 ảnh, 2090 nhóm pHash. Ngưỡng được hiệu chỉnh ngoài phần đánh giá, mục tiêu recall 90%.

H chặn 111 ảnh có hộp đúng. Trong đó có 88 ảnh chỉ có khói, 13 ảnh chỉ có lửa và 10 ảnh có cả hai. 33 ảnh có hộp đúng đạt confidence từ 0,25.

B dùng confidence trung bình. B_split thêm ngưỡng riêng và ràng buộc theo lớp.

| Nhóm | Recall ảnh | Báo giả | FPR | Đúng lớp | Chỉ khói | Khói | Lửa |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 89.70% | 58 | 4.35% | 89.55% | 82.05% | 86.01% | 91.92% |
| B_split | 92.38% | 82 | 6.16% | 92.12% | 86.88% | 89.71% | 91.81% |

Recall ảnh dùng tiêu chí E8. Bốn cột cuối yêu cầu lớp kích hoạt có hộp đúng. H chỉ quyết định ở cấp ảnh. Ảnh chỉ có khói không cung cấp thời điểm khói xuất hiện.

Chỉ dùng điểm có sẵn và hiệu chỉnh ngưỡng. Chưa chạy mô hình mới hoặc bootstrap.
