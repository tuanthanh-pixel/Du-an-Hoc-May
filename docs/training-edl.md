# Huấn luyện YOLO11n + EDL — bước 5–6

Cập nhật: 2026-12-18. Tài liệu này ghi lại ba lần huấn luyện nhánh đề xuất, các lỗi đã sửa, kết quả validation/test so với baseline và các việc cần làm tiếp. Số liệu baseline lấy từ [training-baseline.md](training-baseline.md).

## Tóm tắt

- *Cập nhật 2026-12-21:* bản Dirichlet trong tài liệu này đã được thay bằng E1 (nhánh evidence Beta). Kết quả E1, E1b, E1c và quyết định chọn mô hình nằm trong [de-xuat-mo-hinh-va-uncertainty.md](de-xuat-mo-hinh-va-uncertainty.md), mục 4b–4d.
- Run chốt là `runs/proposed/yolo11n_edl-3`, checkpoint `best.pt` ở epoch 81, mã nguồn tại commit `8d4970c` (nhánh `sua-loss-edl`).
- Trên validation và test, YOLO11n + EDL **ngang baseline** về phát hiện: chênh lệch mAP dưới 0,004, nhỏ hơn mức có thể kết luận từ một seed.
- AUROC vacuity 0,951 trên test **không phải đóng góp riêng của EDL**: kiểm tra trên validation (2026-12-18) cho thấy vacuity tương quan 1,000 với `1 − confidence` và không giảm báo động giả so với chỉ dùng confidence. Chi tiết trong [de-xuat-mo-hinh-va-uncertainty.md](de-xuat-mo-hinh-va-uncertainty.md), mục 4.
- Xác suất lớp hậu nghiệm chưa được hiệu chuẩn: ECE 0,454.

## Cấu hình

Giống baseline: YOLO11n khởi tạo từ `yolo11n.pt`, cùng split train/validation (`reports/eda/validation_split.json`), seed 3407, ảnh 640 px, tối đa 100 epoch, patience 10, batch tự chọn (hiệu lực 11), NVIDIA GeForce RTX 3050 Laptop GPU, Ultralytics 8.4.239, PyTorch 2.6.0+cu124, Python 3.13.17. EDL dùng `kl_weight` 1,0 anneal trong 50 epoch (`configs/edl_train.yaml`). Checkpoint tốt nhất được chọn theo mAP@50:95 trên validation.

## Hàm loss sau khi sửa

Với mỗi anchor, logit lớp `z` cho evidence `e = softplus(z)`, `alpha = e + 1`, `S = sum(alpha)`:

- **Anchor dương:** EDL expected-MSE + KL về Dirichlet đều (anneal), nhân trọng số chất lượng của assigner.
- **Mọi anchor:** BCE của YOLO với nhãn mềm là điểm chất lượng của assigner (0 ở anchor nền). Bản pilot ban đầu chỉ có BCE âm trên anchor nền.
- **Assigner (TaskAlignedAssigner):** nhận `sigmoid(z)` như YOLO gốc. Bản pilot đưa vào xác suất Dirichlet `alpha / S`.
- **Hộp:** CIoU + DFL của YOLO, không đổi.
- **Suy luận:** điểm đưa vào NMS là belief mass `e_k / S`; vacuity `K / S` và xác suất hậu nghiệm được giữ làm dữ liệu phụ.

## Lịch sử các lần chạy

| Run | Mã nguồn | Epoch | Thời gian | Best val mAP@50 | Best val mAP@50:95 | Nguyên nhân / ghi chú |
|---|---|---:|---:|---:|---:|---|
| `yolo11n_edl` | `c08da16` + sửa validator | 100 | 4,4 giờ | 0 | 0 | Không phát hiện được gì ở mọi epoch |
| `yolo11n_edl-2` | `b250d36` | 44 | 2,0 giờ | 0,471 | 0,226 | Học được nhưng kém baseline xa |
| `yolo11n_edl-3` | `8d4970c` | 91 | 4,1 giờ | 0,717 | 0,401 | Run chốt |

### Run 1 — mAP bằng 0

BCE âm trên anchor nền đẩy toàn bộ logit lớp xuống rất thấp (logit lớn nhất đo được khoảng −24 trên ảnh validation, baseline khoảng 1,2). Ở logit thấp, đạo hàm của softplus gần 0, nên số hạng EDL trên anchor dương không kéo logit lên được. Sửa bằng cách dùng BCE với nhãn chất lượng trên mọi anchor.

Cùng lúc sửa hai lỗi tích hợp:

- `EDLDetectionTrainer` thiếu `get_validator()`, nên trong lúc train Ultralytics dùng validator mặc định và đọc vacuity/xác suất hậu nghiệm như các lớp 2–4. Trên dữ liệu tổng hợp, cùng một checkpoint cho mAP@50 0 với validator mặc định và 0,218 với validator EDL; đánh giá cuối run cũng bị lỗi.
- `src/evaluate_test.py` truyền `data` dạng dict; Ultralytics 8.4.239 yêu cầu đường dẫn YAML.

### Run 2 — kém baseline

Assigner nhận `alpha / S`. Khi evidence nhỏ, giá trị này gần 0,5 ở mọi anchor, nên assigner gần như chỉ gán theo IoU. Kiểm chứng:

- Đánh giá lại `best.pt` của run 2 trên validation với điểm sigmoid thay cho belief mass (`src/diagnose_edl.py`): mAP@50 0,4718 so với 0,4714. Hàm điểm không phải nguyên nhân.
- Thí nghiệm có kiểm soát trên dữ liệu tổng hợp (20 epoch, cùng seed): baseline 0,297 / 0,174; EDL run 2 0,253 / 0,159; EDL với assigner dùng sigmoid 0,303 / 0,183; thêm `kl_weight` 0,1 được 0,295 / 0,172 (mAP@50 / mAP@50:95). Giảm KL không giúp nên không áp dụng.

## Kết quả validation (epoch tốt nhất)

| Chỉ số | Baseline (epoch 76) | YOLO11n + EDL (epoch 81) |
|---|---:|---:|
| Precision | 0,7579 | 0,7282 |
| Recall | 0,6568 | 0,6730 |
| mAP@50 | 0,7173 | 0,7173 |
| mAP@50:95 | 0,4019 | 0,4014 |
| ECE xác suất lớp (IoU 0,5) | — | 0,4542 |
| AUROC vacuity phân biệt detection sai | — | 0,9388 |

So cùng epoch, đường mAP@50:95 của hai mô hình gần như trùng nhau (epoch 30: 0,365 so với 0,365; epoch 80: 0,402 so với 0,401).

## Kết quả test

Đánh giá một lần sau khi chốt checkpoint, bằng `src/evaluate_test.py`, toàn bộ 4.306 ảnh / 5.189 đối tượng của tập test, ảnh 640 px. Kết quả JSON: `reports/edl/test_metrics_yolo11n_edl.json`.

| Tập/lớp | Baseline P | Baseline R | Baseline mAP@50 | Baseline mAP@50:95 | EDL P | EDL R | EDL mAP@50 | EDL mAP@50:95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tổng | 0,7787 | 0,6900 | 0,7642 | 0,4384 | 0,7718 | 0,6992 | 0,7653 | 0,4414 |
| Smoke | 0,813 | 0,759 | 0,819 | 0,501 | 0,818 | 0,772 | 0,824 | 0,505 |
| Fire | 0,744 | 0,621 | 0,709 | 0,375 | 0,725 | 0,627 | 0,707 | 0,378 |

Chỉ số bất định của EDL trên test: ECE 0,4543; AUROC vacuity 0,9514; vacuity trung bình 0,9527 trên 59.809 detection (ngưỡng confidence 0,001 của validator).

Giới hạn khi đọc bảng:

- Baseline được đánh giá trên CPU, EDL trên GPU. Sai khác do thiết bị thường nhỏ nhưng chưa được đo.
- Mỗi mô hình chỉ có một seed. Chênh lệch 0,001–0,003 mAP không đủ để kết luận mô hình nào tốt hơn.
- Theo `reports/eda/eda.md`, 1.979/4.306 ảnh test có pHash gần ảnh train (Hamming ≤ 8). Kết quả test có thể lạc quan cho cả hai mô hình.
- Thời gian suy luận EDL 2,96 ms/ảnh trên GPU (batch 8, không tính tiền/hậu xử lý) không so được với 23,4 ms/ảnh CPU của baseline.

## Tái lập

```powershell
python src/run_edl.py --device 0           # train, tự chạy tiếp nếu bị ngắt; ghi BAO_CAO_TIEN_DO_EDL.md
python src/diagnose_edl.py --weights runs/proposed/yolo11n_edl-3/weights/best.pt
python src/evaluate_test.py --weights runs/proposed/yolo11n_edl-3/weights/best.pt --device 0 --name yolo11n_edl_test
```

`src/run_edl.py` tự dừng nếu mAP@50 validation vẫn dưới 0,01 ở epoch 3, và chỉ cho chạy test (`--test`) khi run đã hoàn thành với mAP@50 validation ≥ 0,3. Đường cong theo epoch của run chốt: `reports/edl/results_yolo11n_edl-3.csv`.

## Bước tiếp theo

Thứ tự ưu tiên; mọi lựa chọn dựa trên validation. Tập test đã dùng một lần cho cả hai mô hình, nên không dùng lại để chọn biến thể.

1. ✅ *Đã làm 2026-12-18: vacuity trùng confidence, không giảm báo động giả; xem [de-xuat-mo-hinh-va-uncertainty.md](de-xuat-mo-hinh-va-uncertainty.md), mục 4.* **Kiểm tra vacuity có thêm thông tin ngoài confidence không.** Với `K = 2`, belief của hai lớp cộng vacuity luôn bằng 1, nên `vacuity = 1 − confidence − b_khác`. BCE và KL đều đẩy evidence của lớp còn lại về 0, khiến vacuity gần như là hàm của confidence. Trên mô hình EDL train bằng dữ liệu tổng hợp, tương quan giữa vacuity và `1 − confidence` là 0,9997 và `b_khác` trung bình 0,001. Cần đo trên validation với checkpoint thật: AUROC của vacuity, của `1 − confidence` (EDL) và của `1 − confidence` (baseline). Nếu ba giá trị gần bằng nhau thì AUROC 0,95 không phải đóng góp riêng của EDL, và bộ lọc kép "Confidence > T1 và Uncertainty < T2" ở Bước 6 tương đương một ngưỡng confidence.
2. **Nếu vacuity dư thừa:** cần thiết kế để độ bất định mang thông tin độc lập, ví dụ tách điểm phát hiện (sigmoid/BCE) khỏi nhánh evidence phân loại có logit riêng, hoặc so sánh với MC-Dropout trong lộ trình. Đây là thay đổi phương pháp, cần nhóm thống nhất trước khi train.
3. **Hiệu chuẩn xác suất lớp (ECE 0,454).** Evidence trên detection hầu như nhỏ (vacuity trung bình 0,95), nên xác suất hậu nghiệm gần 0,5. Có thể thử hiệu chỉnh hậu kỳ (temperature/scale evidence) chỉ trên validation, không cần train lại; hoặc nêu rõ là hạn chế.
4. **Tập test sạch.** Loại các ảnh test gần trùng train/validation như `reports/eda/eda.md` đã đề ra, đánh giá lại cả baseline và EDL trên cùng GPU. Quy trình lọc phải chốt trước khi xem kết quả.
5. **Độ tin cậy thống kê.** Thêm 2–3 seed cho mỗi mô hình hoặc khoảng tin cậy bootstrap trên tập đánh giá trước khi kết luận về chênh lệch nhỏ.
6. **Lớp fire.** Recall test khoảng 0,63, thấp hơn smoke (0,77). Phân tích lỗi theo kích thước đối tượng trước khi thử ảnh 960/1280, head P2 hoặc SAHI (xem `cac-loi-co-the-gap-phai.md`, mục 3).
7. **Bước 7.** Đo FPS/độ trễ toàn pipeline trên thiết bị triển khai.
