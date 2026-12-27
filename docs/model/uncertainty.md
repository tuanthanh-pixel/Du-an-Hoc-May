# Độ bất định và rủi ro dự đoán

## Đọc kết quả của từng hộp

| Đại lượng | Cách tính | Cách dùng |
|---|---|---|
| Confidence | Sigmoid của điểm phân lớp YOLO | Xếp hạng hộp, NMS và hiển thị |
| Beta p | α / (α + β) | Xác suất trung bình của lớp theo nhánh bằng chứng |
| Beta u | 2 / (α + β) | Độ bất định do lượng bằng chứng hạn chế |
| `fp_risk` | Điểm mô hình E7b đã học từ hộp đúng và sai | Hỗ trợ người xem kiểm tra từng hộp |
| `background_risk` | 1 − điểm cảnh báo E8 | Đánh giá ở cấp toàn ảnh khi có ứng viên |

Trong [đầu phát hiện Beta](../../src/edl_beta.py), mỗi lớp có hai kênh bằng chứng. Đặt α = 1 + bằng chứng ủng hộ và β = 1 + bằng chứng phản đối. Ví dụ, hai cặp (3, 1) và (30, 10) cùng cho p = 0,75 nhưng u lần lượt là 0,50 và 0,05. Vì thế u cao biểu thị ít bằng chứng. Không diễn giải u = 0,50 thành xác suất dự đoán sai 50%.

Nhánh phân lớp YOLO học BCE theo nhãn chất lượng. Nhánh Beta dùng BCE kỳ vọng và KL phạt bằng chứng sai. Loss trên anchor dương và nền được lấy trung bình riêng. Đầu phân lớp vẫn cung cấp điểm cho bộ gán nhãn và NMS.

## Vì sao thay vacuity Dirichlet?

Trong mô hình cũ có hai lớp, vacuity bằng 1 trừ tổng belief hai lớp. Khi belief của lớp còn lại gần 0, vacuity gần bằng 1 − confidence. [Phân tích E1](../../reports/model/edl/uncertainty_analysis_val_e1.json) ghi tương quan Pearson 0,99998 với Dirichlet và 0,5070 với Beta u. Dù bớt trùng thông tin, Beta u riêng chỉ đạt AUROC 0,5421 trong các khoảng confidence của E1.

## Đo lại trên validation

Trên máy có dữ liệu D-Fire và GPU, chạy `python -m src.evaluation.analyze_uncertainty --out runs/e1_recheck`. Chọn thư mục đầu ra mới để giữ kết quả cũ. Có thể chỉ định trọng số bằng `--baseline` và `--edl-beta`.

- Baseline ưu tiên `runs/baseline/baseline_yolo11n_ket_qua/best.pt`, sau đó tìm `runs/baseline/yolo11n/weights/best.pt`.
- Beta ưu tiên lượt đã hoàn thành trong `runs/training_state_edl_beta.json` nếu còn trọng số. Khi thiếu trạng thái hoặc trọng số đó, chương trình tìm `runs/proposed/yolo11n_edl_beta/weights/best.pt`.

Cách chọn này chỉ áp dụng cho phân tích. Demo Python vẫn kiểm tra mã SHA-256 của checkpoint Beta đã chốt cho E8.

## Giá trị bổ sung sau khi biết confidence

[E7b](../../reports/e7b/README.md) ghép cặp hộp sai và đúng cùng lớp, cùng phần đánh giá và cùng khoảng confidence rộng 0,01. Conditional AUROC đạt 0,50 khi xếp hạng ngẫu nhiên. Quy tắc ghép cặp khác E1 nên chỉ so sánh các phương án trong cùng phép đo.

Trên 6.407 cặp có confidence từ 0,25, điểm 1 − confidence đạt 0,5174, u riêng đạt 0,5773, ngữ cảnh kết hợp đạt 0,6302 và thêm u đạt 0,6387. Chênh lệch ghép cặp +0,0084 có khoảng tin cậy 95% từ −0,0070 đến +0,0241. Trên toàn bộ các cặp, u riêng chỉ đạt 0,5204.

Trên [test ảnh đã lọc](../../reports/e8/README.md), phương án bỏ u khỏi cổng cảnh báo có 12 báo giả, E8 có 15. Cả hai vẫn dùng cùng mạng Beta. Kết quả chưa tách được ảnh hưởng của việc huấn luyện nhánh Beta. Xem [đối chứng BCE và giới hạn dữ liệu](../../reports/model/edl/confidence_controlled_e1_e1c.md) và [bảng E15](../../reports/e15/boxes.csv).
