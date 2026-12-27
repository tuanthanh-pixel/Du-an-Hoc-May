# Đánh giá phát hiện và cảnh báo trên ảnh

[Tổng hợp E15](../../reports/e15/README.md) · [Cấu hình đã khóa](../../reports/e8/locked.json) · [Kết quả từng ảnh](../../reports/e8/test.csv)

## Tạo lại báo cáo từ kết quả có sẵn

Cài [môi trường báo cáo](../setup.md#chỉ-tạo-báo-cáo-e15) từ `requirements/report.txt`. Từ thư mục gốc chạy lệnh sau.

```powershell
python -m src.reporting.generate_report
```

Lệnh kiểm tra mã SHA-256 của cấu hình và danh sách test, đối chiếu ngưỡng, trạng thái, số báo giả và recall theo từng ảnh, rồi ghi bảng và biểu đồ vào `reports/e15/`. Không cần chạy lại YOLO hoặc đọc ảnh test. Muốn tạo lại riêng biểu đồ E8 và bảng lỗi theo lớp, dùng `python -m src.risk.report_alerts`.

## Đơn vị đánh giá

| Câu hỏi | Chỉ số | Nguồn |
|---|---|---|
| Mạng phát hiện đối tượng tốt đến đâu? | Precision, recall đối tượng, mAP@50 và mAP@50–95 tại epoch tốt nhất theo mAP@50–95 validation | [detectors.csv](../../reports/e15/detectors.csv) |
| Cùng confidence, hộp sai có được xếp rủi ro cao hơn? | Conditional AUROC của cặp FP–TP và khoảng tin cậy 95% | [boxes.csv](../../reports/e15/boxes.csv) |
| Có cảnh báo đúng trên ảnh dương và bao nhiêu ảnh nền bị báo? | Recall cảnh báo ảnh và tỷ lệ báo giả FPR | [alerts.csv](../../reports/e15/alerts.csv) |

Recall cảnh báo lấy số ảnh dương được báo và có ít nhất một hộp đúng lớp, IoU ≥ 0,5, confidence ≥ 0,01 chia cho toàn bộ ảnh dương. Recall hiển thị yêu cầu hộp đúng đạt 0,25. FPR lấy số ảnh nền ở trạng thái `alert` chia cho toàn bộ ảnh nền. `review` được đếm riêng.

## Hiệu chỉnh trên validation

1. Dùng dự đoán của [Beta EDL](../model/training.md) để học [rủi ro ảnh E6](../../reports/model/e6/README.md). Đánh giá [đặc trưng hộp E7](../../reports/model/e7/README.md) và [ngữ cảnh E7b](../../reports/e7b/README.md) riêng. Mỗi báo cáo có lệnh tạo dữ liệu từ checkpoint.
2. Chia 3.274 ảnh validation thành năm phần, giữ nguyên 2.090 nhóm pHash. Trong mỗi lượt, dùng hai phần để học, hai phần để hiệu chỉnh, một phần để đo.
3. Chọn ngưỡng lớn nhất thỏa recall ảnh ≥ 90% và recall có trọng số ≥ 92%. Mỗi ảnh của nhóm kích thước n nhận trọng số 1/√n. E8 đạt recall 90,73% và FPR 2,33% khi gộp dự đoán ngoài phần học.
4. Để chốt hệ thống, học trên phần 2, 3, 4 và hiệu chỉnh trên phần 0, 1. Khóa hệ số và ngưỡng trước khi đánh giá cuối. [Quy trình E8](../../reports/e8/README.md) ghi rõ các tệp đầu vào, cách lấy mẫu bootstrap và kết quả từng lớp.

## Test sau lọc pHash

Nối các ảnh có khoảng cách Hamming giữa hai pHash 64 bit ≤ 8. Loại toàn bộ nhóm liên thông chạm train hoặc validation, kể cả qua ảnh trung gian. [Danh sách còn lại](../../reports/e8/clean.csv) gồm 1.963/4.306 ảnh thuộc 1.945 nhóm.

E8 đạt 1.220/1.272 ảnh dương đúng (95,91%) và 15/691 ảnh nền báo giả (2,17%). Hai khoảng tin cậy 95% lần lượt là 94,76–96,94% và 1,12–3,40% qua 2.000 lần bootstrap theo nhóm với ngưỡng cố định. Lệnh `python -m src.training.run_edl --test` đánh giá detector trên test gốc, không tái lập phép đo E8. Giữ nguyên test đã đo. Dùng tập độc lập mới khi thay đổi mô hình sau khi xem kết quả.
