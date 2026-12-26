# Các phương án đã thử và lý do dừng

Nhóm giữ YOLO11n + Beta EDL với ngưỡng E8. Tiêu chí lựa chọn ưu tiên ít báo giả trên ảnh nền trong các cấu hình đạt recall ảnh tối thiểu 90% trên validation. [Bảng so sánh E15](../../reports/e15/alerts.csv) giữ các giá trị trước khi làm tròn.

## Dirichlet và đối chứng BCE

Ba lần huấn luyện Dirichlet đã giúp nhóm xác định các lỗi trước khi chuyển sang nhánh Beta độc lập.

| Lượt | mAP@50–95 validation | Phát hiện và thay đổi |
|---|---:|---|
| [Lần 1](../../reports/model/edl/results_yolo11n_edl_failed.csv) | 0 | Anchor nền kéo logit lớp xuống thấp. Nhóm sửa BCE theo nhãn chất lượng trên mọi anchor và dùng validator đọc được đầu ra EDL. |
| [Lần 2](../../reports/model/edl/diagnose_score_function_yolo11n_edl-2.json) | 0,226 | Khi ít bằng chứng, xác suất hậu nghiệm gần 0,5 khiến bộ gán nhãn khó phân biệt anchor. Chỉ thay điểm suy luận hầu như không thay đổi mAP. |
| [Lần 3](../../reports/model/edl/results_yolo11n_edl-3.csv) | 0,401 | Dùng sigmoid cho bộ gán nhãn. Khả năng phát hiện gần baseline nhưng vacuity vẫn gần trùng 1 − confidence. |

[Beta EDL](uncertainty.md) tách nhánh bằng chứng ra khỏi logit dùng cho phát hiện. Đối chứng E1c dùng nhánh phụ BCE. Nhóm chỉ có [kết quả tổng hợp ba seed](../../reports/model/edl/confidence_controlled_e1_e1c.md) của E1c, thiếu dự đoán từng hộp để so sánh ghép cặp.

## So sánh E8b đến E8e

Cùng 1.942 ảnh dương và 1.332 ảnh nền thuộc 2.090 nhóm pHash, năm phần validation. Các cấu hình có ngưỡng riêng. Kết quả dưới đây dùng cùng định nghĩa [recall và tỷ lệ báo giả](../evaluation/detection.md).

| Phương án | Recall ảnh | Báo giả | FPR |
|---|---:|---:|---:|
| [E8 đang dùng](../../reports/e8/README.md) | 90,73% | 31 | 2,33% |
| [E8b D](../../reports/alternatives/e8b/README.md) | 89,70% | 41 | 3,08% |
| [E8c H](../../reports/alternatives/e8c/README.md) | 89,86% | 50 | 3,75% |
| [E8d K](../../reports/alternatives/e8d/README.md) | 92,58% | 64 | 4,80% |
| [E8e MC10 E](../../reports/alternatives/e8e/README.md) | 88,16% | 71 | 5,33% |

### E8b

Deep Ensemble kết hợp ba YOLO11n theo các seed 3407, 0 và 1. Cấu hình D dùng ngữ cảnh, E thêm mức bất đồng. Số báo giả tăng từ 41 lên 51 khi thêm bất đồng. Tốc độ suy luận giảm từ 65,26 FPS của một mạng xuống 24,40 FPS của ensemble trên cùng GPU.

### E8c

Phân nhóm theo lớp và confidence để kiểm tra liệu bất đồng có ích hơn trong từng nhóm. H có 1.745 ảnh dương đúng, thấp hơn E8 17 ảnh và thêm 19 báo giả.

### E8d

K dùng ngưỡng riêng cho khói và lửa. Phương án này phát hiện thêm 36 ảnh dương nhưng phát sinh thêm 33 báo giả. Số cảnh báo có hộp đúng hiển thị giảm từ 1.670 xuống 1.668.

### E8e

Nhóm tinh chỉnh 20 epoch với sáu lớp Dropout2d, xác suất 0,1. Tiêu chí đã khóa dùng 10 lượt lấy mẫu và chính sách E. Cả năm phần phải hiệu chỉnh được, đạt ít nhất 1.762 ảnh dương đúng và tối đa 31 báo giả, đồng thời cải thiện ít nhất một chỉ số. Các lần lấy 5 và 20 mẫu dùng để phân tích độ nhạy. Kết quả chính có 1.712 ảnh đúng và 71 báo giả, nên dừng sau một lần tinh chỉnh.

## Tra cứu lịch sử

Các lệnh và thiết kế thí nghiệm gốc còn trong Git. Đọc bằng `git show 6cead5c:docs/e8e.md` và thay tên tệp tương ứng cho E8b, E8c hoặc E8d. Mã chạy các thí nghiệm này có ở commit `8c60360`. Dùng `git show 6cead5c:docs/training-edl.md` để tra lại lịch sử ba lần huấn luyện Dirichlet.

## Tài liệu tham khảo từ đề xuất ban đầu

- E. H. Alkhammash, "A Comparative Analysis of YOLOv9, YOLOv10, YOLOv11 for Smoke and Fire Detection", *Fire* 8(1):26, 2025 — https://www.mdpi.com/2571-6255/8/1/26
- "Improving Early Fire and Smoke Detection with YOLOv12N via Histogram-Based Contrast Enhancement", IIETA — https://iieta.org/node/22964
- "YOLO-FireAD", arXiv 2505.20884 — https://arxiv.org/pdf/2505.20884
- Ultralytics YOLO26 — https://docs.ultralytics.com/models/yolo26/
- YOLO11 — https://docs.ultralytics.com/models/yolo11/
- "Uncertainty-Aware Post-Detection Framework for Enhanced Fire and Smoke Detection in Compact Deep Learning Models", arXiv 2510.10108 — https://arxiv.org/abs/2510.10108
- "Ev-YOLO: Uncertainty-Aware Object Detection via a Unified Evidential Formulation", arXiv 2609.24668 — https://arxiv.org/pdf/2609.24668
- Shen et al., "Are Uncertainty Quantification Capabilities of Evidential Deep Learning a Mirage?", NeurIPS 2024 — https://arxiv.org/abs/2402.06160
- Feng et al., "A Review and Comparative Study on Probabilistic Object Detection in Autonomous Driving", arXiv 2011.10671 — https://arxiv.org/abs/2011.10671
- Choi et al., "Gaussian YOLOv3", ICCV 2019 — https://arxiv.org/abs/1904.04620
- Li et al., "Generalized Focal Loss V2", CVPR 2021 — https://arxiv.org/abs/2011.12885
- "Monte Carlo DropBlock for Modelling Uncertainty in Object Detection", arXiv 2108.03614 — https://arxiv.org/abs/2108.03614
- Andéol et al., "Confident Object Detection via Conformal Prediction and Conformal Risk Control", arXiv 2304.06052 — https://arxiv.org/abs/2304.06052
- "Learning to Calibrate for Reliable Visual Fire Detection", arXiv 2502.09872 — https://arxiv.org/abs/2502.09872
