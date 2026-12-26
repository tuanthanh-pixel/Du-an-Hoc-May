# Dữ liệu dùng cho báo cáo cuối kỳ

Cập nhật 26/12/2026. Mỗi bảng cần ghi rõ tập dữ liệu, seed, đơn vị đánh giá và cách chọn ngưỡng. Dùng dấu phẩy thập phân trong phần trình bày và giữ độ chính xác gốc trong CSV, JSON.

## Kết quả hiện tại

- [E15 · Mô hình, biểu đồ và giới hạn](e15/README.md)
- [E14 · Mô phỏng chuyển nguồn](e14/README.md)
- [E13 · Video, hai thiết bị và Telegram](e13/README.md)

## Bảng chỉ đường

| Nội dung | Nguồn chính |
|---|---|
| Dữ liệu, nhãn và rò rỉ | [EDA](eda/eda.md), [danh sách ảnh validation](eda/validation_split.json), [đối chiếu pHash](eda/split_leakage_audit.json) |
| Baseline YOLO11n | [Cấu hình và môi trường](baseline/experiment_metadata.json), [86 epoch](baseline/results.csv), [test đã chạy](baseline/test_metrics.json) |
| EDL lần đầu, không học | [100 epoch mAP bằng 0](edl/results_yolo11n_edl_failed.csv), [nguyên nhân và cách sửa](../docs/model/alternative-methods.md) |
| EDL lần 2 và lần 3 | [Chẩn đoán](edl/diagnose_score_function_yolo11n_edl-2.json), [91 epoch](edl/results_yolo11n_edl-3.csv), [test đã chạy](edl/test_metrics_yolo11n_edl.json) |
| E1 Beta | [86 epoch](edl/results_yolo11n_edl_beta.csv), [so sánh ba mô hình](edl/uncertainty_analysis_val_e1.json), [bootstrap bộ lọc](edl/e1_alert_bootstrap_v2.json) |
| E1 so với E1c | [Tổng hợp ba seed và giới hạn dữ liệu](edl/confidence_controlled_e1_e1c.md) |
| E6 | [Ước lượng rủi ro ảnh nền, chỉ số và ngưỡng](e6/README.md) |
| E7 | [Dự đoán lỗi từng hộp và Conditional AUROC](e7/README.md) |
| E7b | [Ngữ cảnh giữa các hộp, rủi ro ảnh nền và kiểm tra cảnh báo](e7b/README.md) |
| E8 | [Hiệu chỉnh ngưỡng theo nhóm và đánh giá cuối trên D-Fire đã lọc](e8/README.md) |
| E8b | [Deep Ensemble và đóng góp riêng của độ bất đồng](e8b/README.md) |
| E8c | [Độ bất đồng theo lớp, báo giả và ưu tiên kiểm tra ảnh](e8c/README.md) |
| E8d | [Ngưỡng theo lớp, đóng góp của độ bất đồng và so sánh với E8](e8d/README.md) |
| E8e | [MC-Dropout, khả năng phân biệt hộp sai và quyết định giữ E8](e8e/README.md) |
| E10 | [Cảnh báo trên 20 video, báo giả và tốc độ xử lý](e10/README.md), [biểu đồ 534 mẫu](e10/timeline.svg) |
| E11a | [So sánh 9 quy tắc cảnh báo và đóng góp của rủi ro hộp](e11a/README.md), [đối chiếu từng clip](e11a/box_risk_effects.csv) |
| E11b | [Phân cấp cảnh báo trên 534 mẫu E11a](e11b/README.md) |
| E11c | [Đối chiếu PyTorch và ONNX Runtime trên 128 ảnh, phân tích ngoại lệ Beta u](e11c/README.md) |
| E11d | [Đối chiếu WebGPU với PyTorch và kiểm tra ảnh có hồ sơ màu ICC](e11d/README.md) |
| E11e | [Kiểm tra website sau phát hành trên Cloudflare Pages](e11e/README.md) |
| E12 | [Sự kiện và thông báo mô phỏng khi phát lại 20 clip](e12/README.md) |

## Bảng phát hiện đối tượng trên validation

Cùng YOLO11n 640 px, seed 3407. Lấy epoch tốt nhất theo mAP@50:95. Các chỉ số dưới đây được làm tròn đến 3 chữ số thập phân.

| Mô hình | Epoch | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---:|---:|---:|---:|---:|
| Baseline | 76 | 0,758 | 0,657 | 0,717 | 0,402 |
| EDL Dirichlet lần 3 | 81 | 0,728 | 0,673 | 0,717 | 0,401 |
| E1 Beta | 76 | 0,744 | 0,672 | 0,724 | 0,404 |

Recall ở đây tính trên đối tượng. E6 tính recall cảnh báo trên ảnh. E7 kiểm tra khả năng phân biệt hộp đúng và hộp sai trên các hộp YOLO đã sinh. Không ghép ba loại chỉ số vào cùng một cột.

## Giới hạn và lưu trữ

- Tập test ban đầu có 1.979 ảnh gần train và 385 ảnh gần validation. Hai nhóm có thể giao nhau. E6 và E7 chỉ sử dụng validation. E8 khóa cấu hình rồi đánh giá trên 1.963 ảnh sau khi loại các nhóm pHash nối với train hoặc validation. Mọi thay đổi dựa trên kết quả này cần một tập đánh giá độc lập mới.
- E1c chưa có dự đoán theo hộp hoặc checkpoint tại máy này. Số liệu tổng hợp ba seed trong tài liệu gốc chưa được tái tính. Không sử dụng chúng như số liệu của E6 hoặc E7.
- Baseline dừng trước epoch đầu chỉ còn [nhật ký](baseline_attempt.json). Khi dọn dự án, đã bỏ thư mục chạy dở và 29 checkpoint định kỳ của ba lần chạy EDL đã kết thúc. Giữ best.pt, last.pt và last_safe.pt của từng lần chạy EDL. Muốn phục hồi trạng thái tại một epoch trung gian đã xóa sẽ cần huấn luyện lại.
- Đồ thị và hình ví dụ vẫn nằm trong runs/baseline/baseline_yolo11n_ket_qua/bieu_do, runs/proposed và runs/test_evaluation. CSV gốc của E1 nằm trong runs/uncertainty_analysis. Không xóa chúng khi cần tái lập. Xem [ghi chú dọn mã E15](../docs/README.md) để tra lại các script cũ.
- Các bản sao JSON mới của baseline test và E1 bootstrap đã thay đường dẫn máy cá nhân bằng đường dẫn tương đối. Các giá trị đo được giữ nguyên.
