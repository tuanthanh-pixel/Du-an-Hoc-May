# Báo cáo E1b: lặp lại baseline và E1 với seed khác

- Cập nhật: 2026-12-20 06:08:04

## Tiến độ

| Run | Trạng thái | Epoch | Tốt nhất (epoch) | mAP@50 | mAP@50:95 |
|---|---|---:|---:|---:|---:|
| yolo11n_seed0 | hoàn thành | 86 | 76 | 0.7206 | 0.4023 |
| yolo11n_edl_beta_seed0 | hoàn thành | 100 | 94 | 0.7180 | 0.4028 |
| yolo11n_seed1 | hoàn thành | 98 | 88 | 0.7141 | 0.4008 |
| yolo11n_edl_beta_seed1 | hoàn thành | 84 | 74 | 0.7203 | 0.4034 |

## So sánh trên validation (chỉ dùng confidence)

| Seed | mAP@50:95 baseline | mAP@50:95 E1 | FPR baseline @R0,8 | FPR E1 @R0,8 | FPR baseline @R0,9 | FPR E1 @R0,9 |
|---:|---:|---:|---:|---:|---:|---:|
| 3407 | 0.4019 | 0.4041 | 0.036 | 0.020 | 0.145 | 0.103 |
| 0 | 0.4023 | 0.4028 | 0.066 | 0.027 | 0.160 | 0.101 |
| 1 | 0.4008 | 0.4034 | 0.037 | 0.016 | 0.128 | 0.119 |

## Kết luận theo tiêu chí đặt trước

**Đạt:** ở mọi seed, E1 có báo động giả thấp hơn baseline cùng seed ở cả recall 0,8 và 0,9.

Số liệu là validation; tập test chưa được dùng. Kết quả chi tiết: `runs/seeds/analysis/seed*/summary.json`.
