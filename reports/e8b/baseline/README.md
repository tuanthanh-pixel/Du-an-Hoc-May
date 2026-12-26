# E8b trên D-Fire validation

3274 ảnh, 2090 nhóm pHash. Mục tiêu recall 90%. Kết quả ngoài phần học, không dùng tập test.

| Nhóm | Recall | Khói | Lửa | Báo giả | FPR | Conditional AUROC |
|---|---:|---:|---:|---:|---:|---:|
| A | 90.01% | 88.40% | 95.04% | 85 | 6.38% | 0.5531 |

## Tốc độ

Thiết bị NVIDIA GeForce GTX 1650. Đo theo từng ảnh từ tiền xử lý đến ghép hộp, bỏ 10 ảnh đầu. Chưa gồm đọc ảnh, hồi quy và hiển thị.

- A đạt 38.18 FPS.
- Đỉnh bộ nhớ GPU do PyTorch cấp phát 53.0 MiB.
