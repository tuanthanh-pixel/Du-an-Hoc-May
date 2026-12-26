# E8e · MC-Dropout trên validation

**STOP** với cấu hình chính 10 mẫu, ngữ cảnh và bất định. Phát hiện đúng 1712/1.942 ảnh dương, báo giả 71/1.332 ảnh nền. Chỉ đi tiếp nếu đạt ít nhất 1.762 ảnh đúng và tối đa 31 báo giả, cải thiện ít nhất một chỉ số và mọi phần hiệu chỉnh khả thi.

A là baseline ban đầu. B dùng confidence. C thêm bất định vào B. D dùng ngữ cảnh. E thêm bất định vào D. off là checkpoint đã fine-tune với Dropout tắt.

| Cấu hình | Chính sách | Recall | Chỉ khói | Hiển thị đúng | Báo giả | FPR | Conditional AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | A | 90.01% | 82.54% | 85.22% | 85 | 6.38% | 0.5554 |
| off | B | 89.03% | 80.97% | 84.09% | 83 | 6.23% | 0.5259 |
| off | D | 89.65% | 82.35% | 83.11% | 75 | 5.63% | 0.6477 |
| mc5 | B | 89.13% | 81.26% | 84.35% | 93 | 6.98% | 0.5742 |
| mc5 | C | 88.52% | 80.08% | 83.73% | 88 | 6.61% | 0.6039 |
| mc5 | D | 89.50% | 82.05% | 83.88% | 88 | 6.61% | 0.6592 |
| mc5 | E | 88.41% | 80.08% | 83.01% | 79 | 5.93% | 0.6783 |
| mc10 | B | 89.55% | 81.95% | 84.50% | 90 | 6.76% | 0.5272 |
| mc10 | C | 88.11% | 79.39% | 83.32% | 78 | 5.86% | 0.5656 |
| mc10 | D | 89.24% | 81.46% | 83.26% | 81 | 6.08% | 0.6314 |
| mc10 | E | 88.16% | 79.39% | 82.39% | 71 | 5.33% | 0.6424 |
| mc20 | B | 89.50% | 81.76% | 84.81% | 92 | 6.91% | 0.5227 |
| mc20 | C | 87.95% | 79.39% | 83.26% | 79 | 5.93% | 0.5654 |
| mc20 | D | 89.55% | 81.95% | 83.93% | 84 | 6.31% | 0.6256 |
| mc20 | E | 88.52% | 80.08% | 83.21% | 78 | 5.86% | 0.6388 |

## Phát hiện và tốc độ

| Cấu hình | mAP50 | mAP50–95 | FPS ước tính |
|---|---:|---:|---:|
| baseline | 0.7184 | 0.3960 | 72.71 |
| off | 0.7083 | 0.3869 | 72.66 |
| mc5 | 0.6982 | 0.3772 | 47.11 |
| mc10 | 0.7022 | 0.3812 | 37.13 |
| mc20 | 0.7061 | 0.3839 | 25.62 |

mAP dùng cùng tiền xử lý 640 px và NMS cho mọi cấu hình. FPS tính từ tiền xử lý đến chọn hộp, dùng lại đặc trưng, chưa gồm đọc ảnh và hiển thị.

## Đóng góp của bất định với 10 mẫu

- C_vs_B · Giảm FPR +0.901 điểm phần trăm, khoảng 95% [-0.312, +1.264], 770/1.000 lượt hợp lệ.
- C_vs_B · Đổi recall -1.442 điểm phần trăm, khoảng 95% [-2.019, +0.458], 770/1.000 lượt hợp lệ.
- E_vs_D · Giảm FPR +0.751 điểm phần trăm, khoảng 95% [-0.300, +1.084], 770/1.000 lượt hợp lệ.
- E_vs_D · Đổi recall -1.081 điểm phần trăm, khoảng 95% [-1.719, +0.499], 770/1.000 lượt hợp lệ.

Chỉ đánh giá một lần fine-tune. Không có lượt fine-tune đối chứng không Dropout. Quyết định so với E8 dùng ước lượng điểm trên validation, chưa phải kiểm chứng độc lập. Không tự khởi chạy thêm thí nghiệm.
