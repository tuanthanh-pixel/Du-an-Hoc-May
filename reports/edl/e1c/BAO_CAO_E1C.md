# Báo cáo E1c: nhánh phụ BCE (đối chứng) so với E1 (EDL Beta)

- Cập nhật: 2026-12-21 15:29:58
- E1c giống hệt E1 (cùng nhánh cv4, cùng trọng số loss, cùng lịch train), chỉ thay loss evidential Beta + KL bằng BCE.
- Báo động giả (FPR) = tỉ lệ ảnh âm tính bị báo cháy/khói, ngưỡng chọn trên một nửa validation, đo trên nửa kia, chỉ dùng confidence.

## Tiến độ

| Run | Trạng thái | Epoch | Tốt nhất (epoch) | mAP@50 | mAP@50:95 |
|---|---|---:|---:|---:|---:|
| yolo11n_aux_bce_seed3407 | hoàn thành | 93 | 83 | 0.7231 | 0.4068 |
| yolo11n_aux_bce_seed0 | hoàn thành | 99 | 89 | 0.7200 | 0.4033 |
| yolo11n_aux_bce_seed1 | hoàn thành | 100 | 91 | 0.7200 | 0.4060 |

## So sánh trên validation

| Seed | mAP@50:95 baseline / E1 / E1c | FPR@R0,8 baseline / E1 / E1c | FPR@R0,9 baseline / E1 / E1c |
|---:|---|---|---|
| 3407 | 0.4019 / 0.4041 / 0.4068 | 0.0359 / 0.0203 / 0.0287 | 0.1447 / 0.1027 / 0.0828 |
| 0 | 0.4023 / 0.4028 / 0.4033 | 0.0664 / 0.0266 / 0.0368 | 0.1598 / 0.1012 / 0.1339 |
| 1 | 0.4008 / 0.4034 / 0.4060 | 0.0371 / 0.0165 / 0.0281 | 0.1281 / 0.1188 / 0.1315 |
| TB | | 0.0465 / 0.0211 / 0.0312 | 0.1442 / 0.1076 / 0.1161 |

## Kết luận theo tiêu chí đặt trước

**Không đạt:** ít nhất một seed E1 không thấp hơn E1c. Phần giảm báo động giả của E1 không quy được riêng cho loss evidential.

Thông tin thêm: E1c thấp hơn baseline cùng seed ở cả hai mức recall ở 2/3 seed.

Số liệu là validation; tập test chưa được dùng. Chi tiết: `runs/seeds/analysis_e1c/seed*/summary.json`.
