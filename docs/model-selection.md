# Bước 4 — Chọn mô hình

> **Cập nhật 2026-12-21:** nhánh đề xuất đã đổi sang **E1**: YOLO11n giữ nguyên nhánh phân loại BCE, thêm nhánh evidence Beta riêng theo từng lớp (`src/edl_beta.py`, `configs/edl_beta_train.yaml`). Thiết kế EDL Dirichlet mô tả bên dưới là bản đầu tiên, nay chỉ còn là mốc so sánh. Lý do đổi và kết quả E0–E1c nằm trong [de-xuat-mo-hinh-va-uncertainty.md](de-xuat-mo-hinh-va-uncertainty.md), mục 4–4d.

## Quyết định

Chọn **YOLO11n** làm kiến trúc chung cho hai nhánh thí nghiệm, khởi tạo từ trọng số pretrained `yolo11n.pt`:

| Nhánh | Cấu hình | Mục đích |
|---|---|---|
| Baseline | YOLO11n tiêu chuẩn | Mốc so sánh chất lượng phát hiện, tốc độ và độ hiệu chuẩn |
| Đề xuất | YOLO11n với EDL ở nhánh phân loại lớp của các detection dương đã ghép với ground truth | Ước lượng bất định lớp; giữ nguyên hồi quy hộp và BCE của YOLO để triệt dự đoán nền |

Danh sách lớp lấy từ `data.yaml`: `0=smoke`, `1=fire`. Đặc tả máy đọc được nằm trong `configs/model_selection.yaml`.

## Phạm vi EDL

Với mỗi detection dương, nhánh phân loại đề xuất xuất evidence không âm qua Softplus. Cộng prior Dirichlet đơn vị để tạo tham số `alpha`; xác suất lớp hậu nghiệm là `alpha / sum(alpha)` và vacuity (độ bất định) là `K / sum(alpha)`, với `K=2`. Belief mass `evidence / sum(alpha)` được dùng làm điểm lớp đưa vào NMS; khi evidence gần 0, vacuity tiến gần 1 và belief mass tiến gần 0. NMS giữ vacuity và xác suất lớp hậu nghiệm như dữ liệu phụ để báo cáo uncertainty theo từng detection.

YOLO11 Detect không có nhánh objectness riêng. Vì thế loss đề xuất dùng EDL expected-MSE + KL annealing trên các anchor dương, cộng BCE của YOLO trên mọi anchor với nhãn mềm là điểm chất lượng của assigner (0 ở anchor nền). Assigner nhận `sigmoid(logit)` như YOLO gốc. Hồi quy bounding box và DFL dùng loss YOLO hiện tại.

*Cập nhật 2026-12-18:* bản pilot ban đầu chỉ dùng BCE âm trên anchor nền và đưa xác suất Dirichlet vào assigner; cả hai làm mô hình không học hoặc học kém. Lý do và bằng chứng nằm trong [training-edl.md](training-edl.md).

EDL được tích hợp trong mã dự án tại `src/edl_model.py`; script huấn luyện thử nghiệm là `src/train_edl.py`. Các giá trị đầu tiên trong `configs/edl_train.yaml` là cấu hình pilot, chưa được xác nhận tối ưu. Khi sử dụng, cần chạy kiểm tra forward, loss/backward, validation, NMS, checkpoint và dự đoán uncertainty. Không chỉnh trực tiếp `site-packages`.

## Lý do chọn

- Bản `n` tạo baseline nhỏ, giữ cùng backbone và kích thước mô hình cho phép so sánh công bằng với nhánh đề xuất.
- EDL phù hợp với mục tiêu một lượt suy luận và tạo một điểm bất định phân loại trực tiếp.
- Chỉ thay nhánh phân loại trước giúp giới hạn thay đổi và khoanh vùng ảnh hưởng lên phát hiện; localization và objectness có thể được đối chiếu trực tiếp.
- Tập dữ liệu có nhiều hộp nhỏ. Chưa quyết định tăng kích thước ảnh, dùng bản `s`, thêm head P2 hay tiled inference; các lựa chọn này cần benchmark riêng sau khi có baseline.

## Điều kiện trước khi huấn luyện

1. Cài đặt đúng phiên bản Ultralytics/PyTorch và ghi nhận môi trường.
2. Chạy unit tests, sau đó smoke test model thật: forward, loss/backward (kể cả batch không có positive), validation, NMS, dự đoán kèm vacuity và lưu/đọc checkpoint; thử export nếu cần triển khai ONNX.
3. Dùng cùng split, seed, kích thước ảnh và pipeline đánh giá cho hai nhánh. Không dùng test để chọn cấu hình.
4. Báo cáo mAP@50, mAP@50:95, precision, recall, latency/FPS và calibration/uncertainty trên validation; chỉ đánh giá cuối sau khi xử lý rò rỉ near-duplicate đã ghi trong `reports/eda/eda.md`.

Cấu hình pilot hiện dùng tối đa 100 epoch, batch tự chọn, KL weight 1.0 anneal trong 50 epoch và ảnh 640; đây là điểm khởi đầu để khảo sát, chưa phải siêu tham số đã được chọn bằng validation. Tiếp tục chọn epoch, batch, optimizer, KL schedule, kích thước ảnh và ngưỡng cảnh báo dựa trên validation.
