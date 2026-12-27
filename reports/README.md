# Báo cáo Canh Rừng

**Bắt đầu với [báo cáo E15](e15/README.md)** để lấy kết luận, số liệu và giới hạn của YOLO11n + Beta EDL. Các bảng giữ độ chính xác gốc. Khi trích số liệu, ghi rõ tập dữ liệu, đơn vị đánh giá, seed và ngưỡng.

## Bảng và hình cho báo cáo cuối kỳ

| Nội dung | Bảng | Biểu đồ |
|---|---|---|
| Phát hiện đối tượng trên validation, epoch tốt nhất | [Precision, recall và mAP](e15/detectors.csv) | [So sánh ba mô hình](e15/README.md) |
| Khả năng xếp hạng hộp sai ở cùng confidence | [Conditional AUROC và khoảng tin cậy](e15/boxes.csv) | [Hộp từ confidence 0,25](e15/boxes.png) |
| Cảnh báo trên ảnh và đối chứng | [Recall thực đạt, số báo giả và FPR](e15/alerts.csv) | [Validation](e15/validation.png) · [Test đã lọc](e15/test.png) |
| Video và thời gian phản hồi | [Đo trên hai thiết bị](web/e13/README.md) · [Đổi nguồn](web/e14/README.md) | [534 mẫu video](video/e10/timeline.svg) · [Quy tắc thời gian](video/e11a/comparison.svg) |

Chạy `python -m src.reporting.generate_report` từ thư mục gốc để kiểm tra dữ liệu đã khóa và tạo lại ba bảng CSV, ba biểu đồ PNG. Dùng `python -m src.reporting.system_metrics` để phát lại các quyết định video từ dữ liệu có sẵn. Hai lệnh này không huấn luyện và không gửi Telegram.

## Nguồn số liệu

| Thư mục | Nội dung |
|---|---|
| `eda/` | [D-Fire và nhãn](eda/eda.md) · [Sửa nhãn](eda/label_repairs.json) · [Chia validation](eda/validation_split.json) · [Kiểm tra pHash](eda/split_leakage_audit.json) |
| `model/` | [Baseline](model/baseline/results.csv) · [Beta EDL](model/edl/results_yolo11n_edl_beta.csv) · [Bất định E1](model/edl/uncertainty_analysis_val_e1.json) · [Rủi ro ảnh E6](model/e6/README.md) · [Rủi ro hộp E7](model/e7/README.md) |
| `e7b/` | [Rủi ro hộp theo ngữ cảnh](e7b/README.md) · [Hệ số dùng trong demo](e7b/demo.json) |
| `e8/` | [Hiệu chỉnh cảnh báo](e8/README.md) · [Cấu hình đã khóa](e8/locked.json) · [Hệ số dùng trong demo](e8/demo.json) · [Kết quả test](e8/test.json) |
| `alternatives/` | [Ensemble E8b](alternatives/e8b/README.md) · [Bất đồng theo nhóm E8c](alternatives/e8c/README.md) · [Ngưỡng theo lớp E8d](alternatives/e8d/README.md) · [MC-Dropout E8e](alternatives/e8e/README.md) |
| `video/` | [20 clip E10](video/e10/README.md) · [9 quy tắc E11a](video/e11a/README.md) · [Cảnh báo hai cấp E11b](video/e11b/README.md) |
| `web/` | [ONNX E11c](web/e11c/README.md) · [WebGPU E11d](web/e11d/README.md) · [Cloudflare E11e](web/e11e/README.md) · [Thông báo E12](web/e12/README.md) · [Thiết bị E13](web/e13/README.md) · [Hàng đợi E14](web/e14/README.md) |
| `e15/` | [Tổng hợp cuối kỳ](e15/README.md) và các bảng, hình dùng để trình bày |

## Đọc đúng kết quả

- [Môi trường baseline](model/baseline/experiment_metadata.json) và [môi trường Beta](model/edl/edl_experiment_metadata_yolo11n_edl_beta.json) ghi cấu hình thực tế. Chọn checkpoint theo mAP@50–95 validation. Recall đối tượng, recall cảnh báo ảnh và tỷ lệ clip nhận thông báo có mẫu số khác nhau.
- [Test baseline trước đây](model/baseline/test_metrics.json) và [test Dirichlet](model/edl/test_metrics_yolo11n_edl.json) dùng test gốc. E8 dùng 1.963 ảnh sau khi loại nhóm pHash nối với train hoặc validation. Dùng dữ liệu độc lập mới để kiểm chứng thay đổi sau lần đo này.
- [Đối chứng BCE](model/edl/confidence_controlled_e1_e1c.md) chỉ có số liệu tổng hợp của E1c. [Bootstrap E1](model/edl/e1_alert_bootstrap_v2.json) và các phép so sánh E7b dùng quy tắc riêng. Xem [giới hạn](../docs/limitations.md) trước khi diễn giải đóng góp của EDL.
- Khi cần giải thích các lần huấn luyện trước, xem [lượt baseline gián đoạn](model/baseline/first_attempt.json), [lịch sử ba lượt Dirichlet](../docs/model/alternative-methods.md) và [số liệu lượt thứ ba](model/edl/results_yolo11n_edl-3.csv). Các checkpoint định kỳ đã dọn trước đó chỉ có thể tạo lại bằng cách huấn luyện lại.

## Tra cứu tệp đã lưu trữ

[Danh sách 23 tệp](archive.csv) ghi đường dẫn cũ, dung lượng và SHA-256 của từng bản trong ZIP và Git. Các tệp chủ yếu là dự đoán chi tiết từ những thí nghiệm đã dừng. Bản Windows có thể dùng CRLF trong khi Git lưu LF.

- Trên máy dọn mã, `runs/backups/reports_before_cleanup.zip` lưu toàn bộ 137 tệp ban đầu, gồm cả bốn tệp EDA cục bộ. Giải nén vào thư mục riêng khi cần đối chiếu.
- Trên máy khác có lịch sử Git đầy đủ, lấy tệp theo cột `original_path` từ commit `ef7769e`. Ví dụ dưới đây xuất bảng dự đoán MC-Dropout vào một ZIP riêng. Dùng tên đầu ra mới để giữ các lần xuất trước.

```powershell
New-Item -ItemType Directory -Force -Path runs/backups | Out-Null
git archive --format=zip --output=runs/backups/mc10_original.zip ef7769e -- reports/e8e/validation/mc10_boxes.csv
```

Giữ các tệp dữ liệu gốc và checkpoint của nhóm trong `runs/` và `data/`. Tệp ZIP báo cáo chỉ chứa nội dung của `reports/` trước khi sắp xếp.
