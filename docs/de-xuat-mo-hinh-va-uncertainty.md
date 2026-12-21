# Đề xuất chọn mô hình YOLO và kỹ thuật Uncertainty-aware Learning

Cập nhật: 2026-12-21 (thêm E1c, mục 4d, và quyết định mô hình chính). Tài liệu này so sánh các lựa chọn dựa trên kết quả của nhóm ([training-baseline.md](training-baseline.md), [training-edl.md](training-edl.md)) và các bài báo/dự án công khai, rồi đề xuất phương án và kế hoạch thí nghiệm. Đây là đề xuất cần nhóm thống nhất; các kết luận "tối ưu" phải được xác nhận trên validation của nhóm, không suy ra từ số liệu bài báo.

## Kết luận ngắn

- **Quyết định (2026-12-21): mô hình chính là E1** (YOLO11n + nhánh evidence Beta theo từng lớp, `src/edl_beta.py`, `configs/edl_beta_train.yaml`). Bản EDL Dirichlet (`src/edl_model.py`) chỉ còn là mốc so sánh. Lý do: E1 là mô hình duy nhất có báo động giả thấp hơn baseline ở mọi seed và cả hai mức recall, có FPR trung bình thấp nhất, mAP không đổi. Cách diễn giải bắt buộc trong báo cáo xem mục 4d.
- **Kết quả E1c (mục 4d, 2026-12-21):** đối chứng thay loss evidential bằng BCE thường trên cùng nhánh phụ **không đạt** tiêu chí đặt trước. E1 thấp hơn E1c ở 5/6 phép so sánh, nhưng thua ở seed 3407, recall 0,9. Phần lớn mức giảm báo động giả so với baseline đến từ việc có thêm nhánh giám sát phụ. Loss evidential góp thêm một phần nhỏ hơn, nhất quán ở recall 0,8 (FPR trung bình: baseline 4,7%, E1c 3,1%, E1 2,1%) nhưng không nhất quán ở recall 0,9 (14,4%, 11,6%, 10,8%).
- **Mô hình:** giữ họ **YOLO11**. Ứng viên chính là YOLO11n; sàng lọc thêm YOLO11n ở 960 px và YOLO11s ở 640 px trên validation. YOLO26 chỉ dùng làm mốc so sánh tốc độ/độ chính xác, không làm nền cho uncertainty, vì YOLO26 bỏ DFL và dùng head one-to-one.
- **Uncertainty:** triển khai theo giai đoạn. E0 không cho thấy vacuity Dirichlet hay entropy DFL giảm báo động giả ngoài confidence. E1 là một pilot với nhánh Beta riêng theo từng lớp; chỉ giữ nếu D-Fire validation xác nhận lợi ích. Tầng hiệu chỉnh/ngưỡng cảnh báo là hướng dự phòng nếu E1 không đạt.
- **MC-Dropout** giữ làm đối chứng cho bất định mô hình dưới thay đổi miền, không làm phương pháp chính trước khi E1 được đánh giá.
- **Kết quả E1b (mục 4c, 2026-12-20):** lặp lại với seed 0 và 1, E1 **đạt** tiêu chí đặt trước: ở cả 3 seed, confidence của E1 cho báo động giả thấp hơn baseline cùng seed ở recall 0,8 và 0,9 (trung bình 4,7% → 2,1% và 14,4% → 10,8%), mAP@50:95 ngang nhau (0,401–0,404). `u`/`1 − p` vẫn không thêm thông tin ngoài confidence. Cần thí nghiệm đối chứng để biết hiệu ứng đến từ loss evidential hay chỉ từ việc có thêm một nhánh giám sát phụ.
- **Kết quả E1 (mục 4b, 2026-12-19):** nhánh Beta **không đạt** tiêu chí đặt trước: `u` và `1 − p` gần như không thêm thông tin ngoài confidence (AUROC trong khoảng confidence 0,54). Tuy nhiên chính confidence của mô hình E1 cho ít báo động giả hơn baseline ở cùng recall (10,3% so với 14,5% ở recall 0,9) với mAP tương đương. Đây là quan sát ngoài giả thuyết, từ một seed, cần lặp lại trước khi kết luận.
- **Kết quả E0 (mục 4):** vacuity gần như trùng với confidence và entropy DFL gần như không thêm thông tin; bộ lọc kép không giảm báo động giả.
- **Thước đo quyết định:** độ bất định chỉ có giá trị nếu giảm báo động giả **hơn hẳn việc chỉ nâng ngưỡng confidence** ở cùng recall. Mọi phương án phải được so với mốc này.

## 1. Hiện trạng của nhóm

| Mô hình | Val mAP@50 | Val mAP@50:95 | Test mAP@50 | Test mAP@50:95 | Ghi chú |
|---|---:|---:|---:|---:|---|
| YOLO11n baseline | 0,717 | 0,402 | 0,764 | 0,438 | Test trên CPU |
| YOLO11n + EDL (Dirichlet, K=2) | 0,717 | 0,401 | 0,765 | 0,441 | AUROC vacuity 0,951, ECE 0,454 |

Vấn đề chính của EDL hiện tại: với 2 lớp, `vacuity = 1 − confidence − belief lớp còn lại`, và loss đẩy belief lớp còn lại về 0. Trên mô hình thử, tương quan vacuity với `1 − confidence` là 0,9997. Nếu kết quả này lặp lại trên checkpoint thật, bộ lọc kép "Confidence > T1 và Uncertainty < T2" chỉ tương đương một ngưỡng confidence. Bài NeurIPS 2024 của Shen và cộng sự cũng chỉ ra độ bất định "epistemic" học bằng EDL không giảm dần khi có thêm dữ liệu, nên không nên diễn giải vacuity như độ bất định mô hình.

## 2. Chọn phiên bản YOLO

### Kết quả công bố liên quan

| Nguồn | Dữ liệu / split | Kết quả (mAP@50 / mAP@50:95) |
|---|---|---|
| Alkhammash, *Fire* 2025 | D-Fire, split riêng (15.498/1.723/4.306), 416 px, 100 epoch | YOLO11n 0,78 / 0,458; YOLO11x 0,78 / 0,47 |
| Alkhammash, *Fire* 2025 | Smoke and Fire (11.667 ảnh), 100 epoch | YOLO11n 0,860 > YOLOv10n 0,837 > YOLOv9t 0,829 |
| IIETA 2025 (YOLOv12n + CLAHE) | D-Fire, chia ngẫu nhiên 80:20 | YOLOv10n 0,771; YOLO11n 0,780 / 0,458; YOLOv12n 0,801 / 0,476 |
| YOLO-FireAD (arXiv 2505.20884) | Bộ fire_detection của Paddle | YOLOv12n 0,661 / 0,352; YOLO11n 0,643 / 0,336; YOLOv8n 0,642 / 0,328; YOLOv10n 0,600 / 0,315 |
| Ultralytics docs | COCO, 640 px | YOLO11n 39,5 (2,6M tham số, 6,5 GFLOPs); YOLO11s 47,0 (9,4M, 21,6); YOLO26n 40,9 (2,4M, 5,5); YOLO26s 48,6 (9,5M, 20,9) |

Nhận xét:

- Các bài trên D-Fire dùng split khác nhau; split ngẫu nhiên giữ ảnh gần trùng ở cả train và test nên số liệu thường cao hơn. Không so trực tiếp với kết quả của nhóm.
- Trên dữ liệu khói/lửa, YOLOv12n hơn YOLO11n khoảng 1–2 điểm mAP@50 ở hai bài; YOLOv10n kém nhất ổn định. Chênh lệch này nhỏ hơn biến động do split/seed.
- Tăng kích thước mô hình giúp ít trên D-Fire: YOLO11x (56,9M tham số) bằng YOLO11n về mAP@50 và chỉ hơn 0,012 mAP@50:95. Với khói nhỏ ở xa, độ phân giải đầu vào nhiều khả năng quan trọng hơn kích thước mô hình (giả thuyết cần đo).

### Ràng buộc kỹ thuật của nhóm

- GPU RTX 3050 Laptop 4 GB: YOLO11n 640 px mất khoảng 2,7 phút/epoch. Ước tính YOLO11s 640 px hoặc YOLO11n 960 px mất khoảng 2–3 lần, tức 8–13 giờ cho 100 epoch (chưa đo).
- Mã EDL hiện tại và hướng uncertainty vị trí dưới đây cần head Detect chuẩn có DFL. Kiểm tra trên Ultralytics 8.4.239: YOLO11n/s và YOLO12n có `reg_max = 16` (có DFL), head chuẩn; YOLO26n/s có `reg_max = 1` (không DFL) và head one-to-one.

### Đề xuất

| Vai trò | Mô hình | Lý do |
|---|---|---|
| Nền chính | YOLO11n, 640 px | Đã có pipeline, kết quả và mã EDL chạy được; nhanh nhất để lặp thí nghiệm |
| Sàng lọc độ phân giải | YOLO11n, 960 px | Nhắm khói nhỏ ở xa, mục tiêu "phát hiện sớm" |
| Sàng lọc kích thước | YOLO11s, 640 px | Kiểm tra lợi ích của mô hình lớn hơn trên đúng split của nhóm |
| Mốc tham khảo (không gắn uncertainty) | YOLO26n, 640 px | Phiên bản mới nhất, có STAL cho vật thể nhỏ; chỉ để báo cáo YOLO11 có bị tụt hậu không |
| Tùy chọn nếu còn thời gian | YOLOv12n | Hơn YOLO11n 1–2 điểm trong tài liệu, cùng kiểu head nên gắn được uncertainty; train chậm hơn |

Quy tắc chọn: lấy mô hình nhỏ nhất có val mAP@50:95 cách mô hình tốt nhất không quá 0,01, ưu tiên recall lớp fire, và đạt tốc độ thời gian thực trên GPU của nhóm.

## 3. Chọn kỹ thuật Uncertainty-aware Learning

### So sánh các hướng

| Kỹ thuật | Loại bất định | Chi phí suy luận | Bằng chứng | Phù hợp với đề tài |
|---|---|---|---|---|
| EDL Dirichlet K=2 (hiện tại) | Lớp | 1 lượt | Nhóm: vacuity ≈ 1 − confidence | Thấp: không thêm thông tin cho bộ lọc kép |
| EDL Beta theo từng lớp (Ev-YOLO, 2026) | Lớp, tách khỏi xác suất | 1 lượt, thêm vài kênh | YOLOv8n/KITTI: ECE 0,0335 → 0,0051; mAP@50 giảm 90,95 → 86,30 | Cao, nhưng phải kiểm soát mất mAP |
| Bất định vị trí: Gaussian YOLO, DFL/GFLV2, EDL trên bin DFL | Vị trí hộp | 1 lượt, gần như miễn phí | Gaussian YOLOv3: +3,09/+3,5 mAP, giảm FP; GFLV2: độ nhọn phân phối tương quan IoU, +~2 AP; Ev-YOLO: AUROC vị trí 79 → 94 | Cao: khói có biên mờ; YOLO11 đã có phân phối DFL |
| MC-Dropout / DropBlock | Mô hình (epistemic) | N lượt | DropBlock: mAP tăng nhẹ, Brier giảm nhẹ; Feng et al.: không đáng chi phí | Trung bình: làm đối chứng |
| Deep ensemble | Mô hình | M mô hình | Feng et al.: mAP +0,6, FPS 22 → 3,4–6,1 | Thấp với GPU 4 GB |
| Hậu xử lý có học (arXiv 2510.10108, D-Fire) | Kết hợp confidence + đặc trưng ảnh | +7–9 ms/ảnh | YOLOv8n: P 0,712 → 0,845; R 0,674 → 0,82; mAP@50 0,625 → 0,651 | Trung bình: hiệu quả nhưng ít "learning" trong detector |
| Hiệu chỉnh + conformal risk control | Hiệu chỉnh điểm, đảm bảo recall | Không đáng kể | CRC đạt recall mục tiêu 90% trên YOLOv5m sau fine-tune | Cao cho tầng quyết định cảnh báo |

### Phương án đề xuất: "EDL-Beta + bất định vị trí + quyết định có hiệu chỉnh"

1. **Đầu phân loại EDL Beta theo từng lớp.** Mỗi lớp có hai logit, evidence ủng hộ `e⁺` và phản đối `e⁻` (softplus), `α = e⁺ + 1`, `β = e⁻ + 1`. Xác suất `p = α/(α+β)`; bất định `u = 2/(α+β)`. Vì `p` và `u` là hai bậc tự do riêng, một detection có thể có xác suất cao mà vẫn bất định cao, đúng tình huống "mây trắng giống khói" trong lộ trình. Giữ BCE/nhãn chất lượng và assigner sigmoid như bản sửa hiện tại để không mất mAP; giữ trọng số KL nhỏ (Ev-YOLO phải giới hạn KL của nhánh vị trí ở 0,1 vì với trọng số đầy đủ quá trình train bị sập).
2. **Bất định vị trí từ DFL.** YOLO11 dự đoán phân phối 16 bin cho mỗi cạnh hộp. Đo entropy hoặc độ nhọn (top-k, như GFLV2) của 4 phân phối; có thể đọc ngay trên checkpoint hiện có mà không cần train lại. Biến thể mạnh hơn là EDL trên bin DFL như Ev-YOLO.
3. **Tầng quyết định cảnh báo.** Trên một phần validation: hiệu chỉnh xác suất (temperature scaling), rồi chọn ngưỡng confidence/uncertainty bằng conformal risk control để đảm bảo recall mục tiêu (ví dụ ≥ 90% với fire) và báo tỷ lệ báo động giả trên ảnh âm tính. D-Fire có 9.838 ảnh không có khói/lửa, phù hợp để đo báo động giả ở mức ảnh.
4. **Đối chứng:** MC-Dropout trên head (N = 5–10) để có độ bất định mô hình thật sự, kèm FPS đo trên RTX 3050.

Phương án này giữ một lượt suy luận, khớp mục tiêu thời gian thực, và trả lời trực tiếp câu hỏi của đề tài: độ bất định có giảm báo động giả hơn việc chỉ dùng confidence không.

## 4. Kết quả bước E0 (2026-12-18)

Chạy `src/analyze_uncertainty.py` trên toàn bộ validation (3.274 ảnh: 1.942 có khói/lửa, 1.332 âm tính), 640 px, với `best.pt` của baseline và của EDL lần 3. Detection lấy ở ngưỡng confidence 0,001 như validator; TP là detection ghép được ground truth cùng lớp với IoU ≥ 0,5. Kết quả đầy đủ: `reports/edl/uncertainty_analysis_val.json`.

**Phân biệt detection sai (FP) với đúng (TP), AUROC:**

| Mô hình | Điểm | Tương quan với 1 − confidence | Tất cả detection | Detection có conf ≥ 0,25 | Trong từng khoảng confidence |
|---|---|---:|---:|---:|---:|
| Baseline | 1 − confidence | — | 0,961 | 0,812 | — |
| Baseline | Entropy DFL | 0,254 | 0,757 | 0,553 | 0,525 |
| EDL | 1 − confidence | — | 0,951 | 0,763 | — |
| EDL | Entropy DFL | 0,263 | 0,734 | 0,550 | 0,537 |
| EDL | Vacuity | **1,000** | 0,951 | 0,763 | 0,553 |

**Báo động giả trên 1.332 ảnh âm tính ở recall mục tiêu** (ngưỡng chọn trên một nửa validation, đo trên nửa còn lại, trung bình 2 lượt):

| Mô hình | Bộ lọc | Recall ≥ 0,8: FPR (recall đạt) | Recall ≥ 0,9: FPR (recall đạt) |
|---|---|---:|---:|
| Baseline | Confidence | 0,036 (0,820) | 0,145 (0,902) |
| Baseline | Confidence + entropy DFL | 0,036 (0,812) | 0,145 (0,902) |
| EDL | Confidence | 0,037 (0,809) | 0,140 (0,902) |
| EDL | Confidence + entropy DFL | 0,037 (0,808) | 0,140 (0,902) |
| EDL | Confidence + vacuity | 0,037 (0,809) | 0,140 (0,902) |

Kết luận:

- **Vacuity của EDL hiện tại trùng với confidence** (tương quan 1,000; AUROC giống hệt). AUROC vacuity 0,95 trong [training-edl.md](training-edl.md) chỉ là khả năng phân biệt của chính confidence, không phải đóng góp của EDL.
- **Entropy DFL gần như không thêm thông tin:** trong cùng khoảng confidence, AUROC chỉ 0,52–0,54. Con số này còn chưa trừ phần biến thiên confidence bên trong mỗi khoảng, nên thông tin thật sự thêm vào có thể còn thấp hơn.
- **Bộ lọc kép không giảm báo động giả:** ở cả hai mức recall, ngưỡng bất định tốt nhất là ngưỡng lỏng (không loại gì), nên FPR bằng đúng bộ lọc chỉ confidence.
- **Baseline và EDL ngang nhau** về báo động giả (0,145 so với 0,140 ở recall 0,9).
- **Điểm vận hành quan trọng hơn loại mô hình:** nâng recall từ 0,8 lên 0,9 làm báo động giả tăng khoảng 4 lần (0,036 lên khoảng 0,14, tức khoảng 190/1.332 ảnh âm tính).

Hệ quả cho kế hoạch:

- Giả thuyết "Confidence > T1 và Uncertainty < T2 giảm báo động giả" bị bác bỏ cho EDL Dirichlet và cho entropy DFL trên D-Fire.
- E1 (EDL Beta theo từng lớp) là phép thử cuối cho độ bất định một lượt, vì đây là phương án duy nhất trong danh sách có bậc tự do bất định tách khỏi xác suất. Tiêu chí thành công phải đặt trước khi train: trên validation, AUROC trong từng khoảng confidence ≥ 0,6 **và** FPR ở recall 0,9 thấp hơn bộ lọc chỉ confidence.
- Nếu E1 không đạt, đóng góp chính của đề tài nên chuyển sang tầng quyết định có hiệu chỉnh (chọn điểm vận hành có đảm bảo recall bằng conformal risk control) và báo cáo kết quả âm tính về độ bất định một lượt; MC-Dropout dùng để kiểm tra độ bất định mô hình.

## 4b. Kết quả E1 trên D-Fire validation (2026-12-19)

Run `runs/proposed/yolo11n_edl_beta`, code `9e3b56f`, cấu hình `configs/edl_beta_train.yaml` (seed 3407, 640 px, batch 10). Dừng sớm ở epoch 86, tốt nhất epoch 76, 4,3 giờ trên RTX 3050 Laptop. Phân tích bằng `src/analyze_uncertainty.py` trên 3.274 ảnh validation; số liệu gốc: `reports/edl/uncertainty_analysis_val_e1.json`.

**Phát hiện (epoch tốt nhất):**

| Mô hình | P | R | mAP@50 | mAP@50:95 |
|---|---:|---:|---:|---:|
| Baseline | 0,758 | 0,657 | 0,717 | 0,402 |
| EDL Dirichlet (run 3) | 0,728 | 0,673 | 0,717 | 0,401 |
| EDL Beta (E1) | 0,744 | 0,672 | 0,724 | 0,404 |

So cùng epoch, mAP@50:95 của ba mô hình gần như trùng nhau (epoch 50: 0,392 / 0,393 / 0,393).

**Điểm bất định của E1, phân biệt detection sai với đúng (AUROC):**

| Điểm | Tương quan với 1 − confidence | Tất cả | conf ≥ 0,25 | Trong từng khoảng confidence |
|---|---:|---:|---:|---:|
| 1 − confidence | — | 0,957 | 0,810 | — |
| `u` (Beta) | 0,507 | 0,949 | 0,749 | 0,542 |
| `1 − p` (Beta) | 0,462 | 0,950 | 0,749 | 0,541 |
| Entropy DFL | 0,249 | 0,744 | 0,546 | 0,535 |

ECE của `p` là 0,641, kém hơn bản Dirichlet (0,454).

**Báo động giả trên 1.332 ảnh âm tính** (ngưỡng chọn trên một nửa validation, đo trên nửa còn lại; trong ngoặc là FPR từng nửa):

| Mô hình | Bộ lọc | Recall ≥ 0,8 | Recall ≥ 0,9 |
|---|---|---:|---:|
| Baseline | Confidence | 0,036 (0,039; 0,033) | 0,145 (0,132; 0,158) |
| EDL Dirichlet | Confidence | 0,037 (0,026; 0,047) | 0,140 (0,149; 0,131) |
| EDL Beta | Confidence | 0,020 (0,020; 0,021) | 0,103 (0,089; 0,117) |
| EDL Beta | Confidence + `u` | 0,018 (0,016; 0,021) | 0,102 (0,089; 0,115) |
| EDL Beta | Confidence + `1 − p` | 0,018 (0,016; 0,021) | 0,102 (0,089; 0,115) |

Đối chiếu với tiêu chí đặt trước:

- AUROC trong từng khoảng confidence ≥ 0,6: **không đạt** (0,54).
- Bộ lọc kép giảm báo động giả so với chỉ dùng confidence của cùng mô hình: **không đạt có ý nghĩa** (0,102 so với 0,103 ở recall 0,9; ở recall 0,8 chênh khoảng 1–2 ảnh mỗi nửa).

Quan sát ngoài giả thuyết: **confidence của mô hình E1** cho ít báo động giả hơn baseline ở cả hai nửa validation và cả hai mức recall (khoảng −45% ở recall 0,8, −29% ở recall 0,9), trong khi mAP gần như bằng nhau. Hai run baseline/EDL Dirichlet khác nhau chỉ 0,005 ở recall 0,9, nên chênh 0,04 của E1 lớn hơn mức dao động giữa hai run đó. Tuy vậy:

- mỗi mô hình chỉ có một seed, và mỗi nửa validation chỉ có khoảng 666 ảnh âm tính (sai số chuẩn của FPR khoảng 0,013);
- nguyên nhân chưa rõ; giả thuyết là loss evidence lấy trung bình trên anchor nền đóng vai trò giám sát phụ cho vùng nền, giúp confidence xếp hạng ảnh âm tính tốt hơn. Chưa có thí nghiệm kiểm chứng giả thuyết này.

Kết luận tạm thời: **không dùng `u`/`p` làm bộ lọc cảnh báo**. Nếu hiệu ứng giảm báo động giả lặp lại với seed khác, đóng góp của E1 là "huấn luyện evidential phụ trợ cải thiện confidence cho cảnh báo mức ảnh", không phải "độ bất định giúp lọc báo động giả". Cách diễn giải này phải nói rõ trong báo cáo.

## 4c. Kết quả E1b: lặp lại với seed 0 và 1 (2026-12-20)

Chạy bằng `src/run_seeds.py` (code `85e97ef`), cùng cấu hình như run gốc, chỉ đổi seed và tắt lưu checkpoint định kỳ. Bốn run mất 3,8–4,9 giờ mỗi run trên RTX 3050 Laptop. Phân tích bằng `src/analyze_uncertainty.py` trên validation, ngưỡng chọn trên một nửa và đo trên nửa còn lại như mục 4b. Số liệu gốc: `reports/edl/e1b/`.

| Seed | Mô hình | Epoch (tốt nhất) | mAP@50 | mAP@50:95 | FPR @ recall 0,8 | FPR @ recall 0,9 |
|---:|---|---:|---:|---:|---:|---:|
| 3407 | Baseline | 86 (76) | 0,717 | 0,402 | 0,036 | 0,145 |
| 3407 | E1 | 86 (76) | 0,724 | 0,404 | 0,020 | 0,103 |
| 0 | Baseline | 86 (76) | 0,721 | 0,402 | 0,066 | 0,160 |
| 0 | E1 | 100 (94) | 0,718 | 0,403 | 0,027 | 0,101 |
| 1 | Baseline | 98 (88) | 0,714 | 0,401 | 0,037 | 0,128 |
| 1 | E1 | 84 (74) | 0,720 | 0,403 | 0,017 | 0,119 |

FPR là tỷ lệ ảnh âm tính (trong 1.332 ảnh validation) có ít nhất một detection vượt ngưỡng confidence, chỉ dùng confidence.

| | Baseline: trung bình (khoảng) | E1: trung bình (khoảng) | Chênh theo từng seed |
|---|---:|---:|---|
| FPR @ recall 0,8 | 0,047 (0,036–0,066) | 0,021 (0,017–0,027) | −44%, −60%, −56% |
| FPR @ recall 0,9 | 0,144 (0,128–0,160) | 0,108 (0,101–0,119) | −29%, −37%, −7% |

Đối chiếu tiêu chí đặt trước: **đạt**. Ở cả 3 seed, E1 thấp hơn baseline cùng seed ở cả hai mức recall.

Cách đọc kết quả:

- Hướng tác động nhất quán ở cả 6 phép so sánh, mAP không đổi. Ở recall 0,8, mức giảm lớn và ổn định. Ở recall 0,9, mức giảm từ 7% đến 37%; seed 1 chỉ giảm 0,009 (khoảng 6 ảnh trên 666 ảnh âm tính mỗi nửa), nhỏ hơn sai số chuẩn của một nửa validation (≈ 0,013).
- Chỉ có 3 cặp seed. Kiểm định dấu một phía cho 3/3 cặp có p = 0,125, nên đây là bằng chứng nhất quán nhưng chưa có ý nghĩa thống kê theo nghĩa chặt.
- Bản thân baseline dao động khá lớn giữa các seed (FPR @ recall 0,8 từ 0,036 đến 0,066), nên không nên so E1 với một run baseline duy nhất.
- `u` và `1 − p` vẫn không thêm thông tin ngoài confidence ở cả hai seed mới (AUROC trong khoảng confidence 0,54–0,57; bộ lọc kép giảm FPR không quá 0,006 so với chỉ dùng confidence).

Điều chưa biết: hiệu ứng đến từ **loss evidential** (BCE kỳ vọng dưới Beta + KL) hay chỉ từ việc **thêm một nhánh giám sát phụ** trên cùng backbone. Nếu là vế sau, không nên gọi đây là đóng góp của Uncertainty-aware Learning. Thí nghiệm đối chứng E1c ở mục 5 trả lời câu hỏi này.

## 4d. Kết quả E1c: đối chứng nhánh phụ BCE (2026-12-21)

Câu hỏi: báo động giả giảm ở E1 là nhờ **loss evidential** hay chỉ nhờ **có thêm một nhánh giám sát phụ**? E1c (`src/aux_bce.py`, `configs/aux_bce_train.yaml`, chạy bằng `src/run_e1c.py`) giữ mọi thứ như E1: cùng nhánh `cv4` 2 kênh mỗi lớp, cùng số tham số và khởi tạo, cùng nhãn nhị phân, cùng cách lấy trung bình trên anchor dương (trọng số chất lượng) và anchor nền, cùng hệ số loss và lịch train. Chỉ thay loss evidential Beta + KL bằng BCE trên `d = l+ − l−`. Đã kiểm tra trước khi train: tách code loss của E1 ra hàm riêng cho ra loss và gradient giống hệt bản `d79f895`. Cùng seed thì E1c và E1 có trọng số khởi tạo giống hệt, và các loss box/cls/dfl trùng nhau.

Ba run (seed 3407, 0, 1) chạy trên RTX 3050 Laptop, 4,6–4,8 giờ mỗi run. Run seed 1 mất 14,3 giờ do máy chạy chậm/gián đoạn, nhưng vẫn đủ epoch và không lỗi. Code chạy là `d79f895` cộng các file E1c chưa commit lúc đó. Metadata từng run ghi danh sách file này trong `git_uncommitted`; nội dung giống commit đẩy lên cùng tài liệu này. Số liệu gốc: `reports/edl/e1c/`.

| Seed | mAP@50:95 baseline / E1 / E1c | FPR @ recall 0,8: baseline / E1 / E1c | FPR @ recall 0,9: baseline / E1 / E1c |
|---:|---|---|---|
| 3407 | 0,402 / 0,404 / 0,407 | 0,036 / **0,020** / 0,029 | 0,145 / 0,103 / **0,083** |
| 0 | 0,402 / 0,403 / 0,403 | 0,066 / **0,027** / 0,037 | 0,160 / **0,101** / 0,134 |
| 1 | 0,401 / 0,403 / 0,406 | 0,037 / **0,017** / 0,028 | 0,128 / **0,119** / 0,132 |
| Trung bình | 0,402 / 0,403 / 0,405 | 0,047 / **0,021** / 0,031 | 0,144 / **0,108** / 0,116 |

FPR tính như mục 4b–4c: chỉ dùng confidence, ngưỡng chọn trên một nửa validation và đo trên nửa kia.

Đối chiếu tiêu chí đặt trước (E1 thấp hơn E1c cùng seed ở cả recall 0,8 và 0,9, với mọi seed): **không đạt**, do seed 3407 ở recall 0,9.

Cách đọc kết quả:

- **Nhánh phụ đóng góp phần lớn.** So với baseline, chỉ thêm nhánh phụ học BCE (E1c) đã giảm FPR trung bình từ 4,7% xuống 3,1% ở recall 0,8 và từ 14,4% xuống 11,6% ở recall 0,9. E1c thấp hơn baseline ở cả hai mức recall ở 2/3 seed; seed 1 ở recall 0,9 thì cao hơn.
- **Loss evidential góp thêm một phần nhỏ hơn.** Ở recall 0,8, E1 thấp hơn E1c ở cả 3 seed (3,1% → 2,1%, khoảng 40% tổng mức giảm). Ở recall 0,9, E1 chỉ thấp hơn ở 2/3 seed (11,6% → 10,8%, khoảng 23% tổng mức giảm).
- **Chênh lệch E1–E1c nhỏ so với nhiễu.** Mỗi nửa validation có khoảng 666 ảnh âm tính, nên 0,01 tương đương khoảng 7 ảnh; sai số chuẩn của FPR trên một nửa khoảng 0,013 ở recall 0,9. Với 3 seed, khác biệt E1–E1c chưa đủ để coi là chắc chắn.
- **mAP không khác.** Chênh dưới 0,003 giữa ba mô hình, E1c nhỉnh hơn một chút ở cả 3 seed.
- **Độ bất định của E1 không tốt hơn bản BCE.** AUROC phân biệt FP/TP trong từng khoảng confidence: `u` của E1 0,542–0,547, còn `u = 4p(1 − p)` của E1c 0,554–0,592. Không bản nào đạt ngưỡng 0,6. Bộ lọc kép giảm FPR so với chỉ dùng confidence không quá 0,006 với E1 và tối đa 0,018 với E1c (seed 0, recall 0,9).

**Quyết định của nhóm:** giữ E1 làm mô hình chính, vì E1 thấp hơn baseline ở mọi seed và cả hai mức recall (tiêu chí E1b), có FPR trung bình thấp nhất, và mAP không đổi. Khi viết báo cáo phải nói đúng phạm vi:

- Được chứng minh (validation, 3 seed): huấn luyện YOLO11n cùng nhánh evidence Beta giảm báo động giả mức ảnh khoảng 25–55% so với baseline ở cùng recall, không mất mAP.
- Phần lớn lợi ích đến từ giám sát phụ trên nhánh `cv4`. Đóng góp riêng của loss evidential chỉ nhất quán ở recall 0,8 và nhỏ hơn nhiễu giữa các seed.
- Không được nói độ bất định `u` của EDL giúp lọc báo động giả. `u` gần như không thêm thông tin ngoài confidence. Uncertainty-aware Learning ở đây là cách **huấn luyện**, không phải bộ lọc lúc suy luận.

### Thiết kế E1 và kiểm tra trước khi train (2026-12-18)

- Nhánh phân loại YOLO giữ nguyên như baseline; thêm nhánh `cv4` song song, xuất evidence ủng hộ/phản đối cho từng lớp (phân phối Beta). Điểm NMS vẫn là sigmoid; mỗi detection có thêm `u = 2/(α+β)` và `p = α/(α+β)` của lớp dự đoán.
- Loss evidence: BCE kỳ vọng dưới Beta + KL loại evidence sai (anneal 10 epoch), lấy trung bình riêng trên anchor dương (trọng số chất lượng) và anchor nền, để anchor nền không đẩy logit về cực âm như lần EDL đầu.
- Thử trên dữ liệu tổng hợp (20 epoch, cùng seed, CPU): mAP@50 / mAP@50:95 = 0,302 / 0,185 (baseline 0,297 / 0,174). Tương quan với `1 − confidence`: `u` 0,43, `1 − p` 0,40 (bản Dirichlet: 1,000). AUROC FP/TP trong từng khoảng confidence: `1 − p` 0,613, `u` 0,568 (bản Dirichlet 0,553). Bộ dữ liệu tổng hợp quá ít ảnh âm tính để đánh giá báo động giả.
- Đã thử ngắt và chạy tiếp qua `src/run_edl.py --variant beta`: nhánh evidence được giữ nguyên khi nạp lại `last.pt`.

### Đánh giá mức độ phù hợp và phạm vi triển khai (2026-12-18)

Hướng uncertainty-aware phù hợp với mục tiêu nghiên cứu của dự án, nhưng các thành phần cần được kiểm chứng tuần tự thay vì ghép cùng lúc. E0 cho thấy Dirichlet-vacuity và entropy DFL chưa giảm báo động giả ngoài confidence trên validation.

- **E1 là pilot tiếp theo, chưa phải mô hình đã được xác nhận.** Code giữ nguyên nhánh phân loại BCE, sigmoid cho assigner và NMS, đồng thời thêm nhánh `cv4` Beta riêng để dự đoán evidence ủng hộ/phản đối. Cách tách này phù hợp hơn với hai nhãn độc lập smoke/fire và tránh thay uncertainty vào điểm detection chính. Kết quả hiện có chỉ là dữ liệu tổng hợp; cần đánh giá trên D-Fire validation trước khi kết luận.
- **Tạm hoãn uncertainty từ DFL/Gaussian.** E0 cho thấy entropy DFL gần như không thêm giá trị cho bài toán lọc báo động ở cùng recall. Chỉ quay lại hướng localization uncertainty nếu có mục tiêu và chỉ số riêng về độ chính xác vị trí hộp.
- **Chọn tiêu chí theo ứng dụng cảnh báo.** Báo cáo recall lớp fire, FPR trên ảnh âm tính ở recall mục tiêu (đặc biệt 0,9), mAP và độ trễ. Chỉ coi Beta có ích nếu giảm FPR so với confidence-only một cách ổn định, không làm giảm đáng kể khả năng phát hiện.
- **Tách dữ liệu theo nguồn/cảnh trước khi hiệu chỉnh.** Chọn ngưỡng và conformal risk control cần tập calibration riêng, tách khỏi train và test; gom ảnh gần trùng hoặc cùng nguồn vào cùng một nhóm để hạn chế rò rỉ. Chỉ dùng test sạch một lần sau khi chốt mô hình. Bảo đảm conformal chỉ được nêu trong phạm vi giả định exchangeability của tập calibration và dữ liệu triển khai.
- **Giới hạn kết luận về miền dữ liệu.** D-Fire là tập ảnh tĩnh thu thập từ nhiều nguồn, không tự đánh giá được báo động theo thời gian trong video giám sát cháy rừng. Nếu hướng tới triển khai video, cần thêm tập video theo camera/cảnh và báo cáo số báo động giả trên đơn vị thời gian.
- **Để MC-Dropout ở vai trò đối chứng sau.** Chỉ ưu tiên nếu câu hỏi tiếp theo là bất định mô hình dưới thay đổi miền; nó không phải cách trực tiếp sửa ECE hoặc chứng minh giảm báo động giả trên phân phối hiện tại.

## 5. Kế hoạch thí nghiệm

Mọi lựa chọn dựa trên validation. Tập test (sau khi lọc ảnh gần trùng) chỉ dùng một lần ở cuối cho mô hình đã chốt và baseline.

| Bước | Việc | Train lại? | Thời gian ước tính |
|---|---|---|---|
| E0 | ✅ Đã làm 2026-12-18, xem mục 4 | Không | — |
| E1 | ✅ Đã chạy 2026-12-19, xem mục 4b. YOLO11n + nhánh evidence Beta theo từng lớp: `src/edl_beta.py`, `configs/edl_beta_train.yaml`, chạy `CHAY_EDL_BETA.bat` (tự chạy phân tích E0 cho cả 3 mô hình khi train xong) | Có | ~4 giờ |
| E1b | ✅ Đã chạy 2026-12-20, xem mục 4c: đạt. Lặp lại baseline và E1 với seed 0 và 1, cùng cấu hình (`src/run_seeds.py`, chạy `CHAY_E1B.bat`; kết quả trong `BAO_CAO_E1B.md`). So FPR chỉ dùng confidence ở recall 0,8/0,9 bằng `src/analyze_uncertainty.py`. Chỉ giữ kết luận nếu E1 thấp hơn baseline cùng seed ở cả hai mức recall, với mọi seed (gồm seed 3407 đã có) | Có | ~4,3 giờ mỗi run, 4 run (~17 giờ) |
| E1c | ✅ Đã chạy 2026-12-21, xem mục 4d: không đạt. Đối chứng: nhánh phụ cùng cấu trúc với E1 nhưng dùng BCE thường thay cho loss evidential (cùng trọng số anchor dương/nền), 3 seed (`src/run_e1c.py`, chạy `CHAY_E1C.bat`; kết quả trong `BAO_CAO_E1C.md`). Tiêu chí: E1 thấp hơn E1c cùng seed ở recall 0,8 và 0,9 với mọi seed. Nhóm vẫn giữ E1 làm mô hình chính, kèm cách diễn giải ở mục 4d | Có | ~4,3 giờ mỗi run, 3 run |
| E2 | Sàng lọc YOLO11n 960 px, YOLO11s 640 px, YOLO26n 640 px (baseline thường) | Có | 8–13 giờ mỗi run (ước tính) |
| E3 | Gắn phương án tốt nhất của E1 vào mô hình chọn ở E2 (nếu khác YOLO11n 640) | Có | Tùy E2 |
| E4 | Nếu E1 không đạt: thử hiệu chỉnh/ngưỡng cảnh báo bằng các fold validation tách theo nguồn/cảnh; giữ một fold calibration riêng và không tuyên bố bảo đảm conformal nếu chưa đáp ứng giả định exchangeability. MC-Dropout là thí nghiệm riêng cho thay đổi miền | Không | Vài giờ |
| E5 | Mô hình chốt: E1. Lọc test gần trùng theo `reports/eda/eda.md` (chốt quy tắc lọc trước khi chạy). Đánh giá một lần **cả 3 seed** của baseline và mô hình chốt trên cùng GPU, báo trung bình và khoảng, không chọn seed đẹp nhất. Ngưỡng cảnh báo chọn trên validation rồi áp nguyên lên test; báo mAP, recall và FPR mức ảnh. Đo FPS toàn pipeline | Không | ~1–2 giờ |

Thước đo báo cáo: mAP@50, mAP@50:95, recall fire, ECE, AUROC/AUPR TP–FP so với `1 − confidence`, tỷ lệ báo động giả mức ảnh ở recall cố định, FPS. Nếu có thời gian, thêm seed hoặc khoảng tin cậy bootstrap cho các chênh lệch nhỏ.

Điểm dừng: nếu E0 cho thấy entropy DFL không hơn `1 − confidence`, và E1 cũng không hơn, thì kết luận trung thực của đề tài là độ bất định một lượt không giúp giảm báo động giả trên D-Fire so với chỉnh ngưỡng confidence; khi đó đóng góp chính chuyển sang tầng quyết định có hiệu chỉnh/conformal.

## Nguồn

- E. H. Alkhammash, "A Comparative Analysis of YOLOv9, YOLOv10, YOLOv11 for Smoke and Fire Detection", *Fire* 8(1):26, 2025 — https://www.mdpi.com/2571-6255/8/1/26
- "Improving Early Fire and Smoke Detection with YOLOv12N via Histogram-Based Contrast Enhancement", IIETA — https://iieta.org/node/22964
- "YOLO-FireAD", arXiv 2505.20884 — https://arxiv.org/pdf/2505.20884
- Ultralytics YOLO26 — https://docs.ultralytics.com/models/yolo26/ ; YOLO11 — https://docs.ultralytics.com/models/yolo11/
- "Uncertainty-Aware Post-Detection Framework for Enhanced Fire and Smoke Detection in Compact Deep Learning Models", arXiv 2510.10108 — https://arxiv.org/abs/2510.10108
- "Ev-YOLO: Uncertainty-Aware Object Detection via a Unified Evidential Formulation", arXiv 2609.24668 — https://arxiv.org/pdf/2609.24668
- Shen et al., "Are Uncertainty Quantification Capabilities of Evidential Deep Learning a Mirage?", NeurIPS 2024 — https://arxiv.org/abs/2402.06160
- Feng et al., "A Review and Comparative Study on Probabilistic Object Detection in Autonomous Driving", arXiv 2011.10671 — https://arxiv.org/abs/2011.10671
- Choi et al., "Gaussian YOLOv3", ICCV 2019 — https://arxiv.org/abs/1904.04620
- Li et al., "Generalized Focal Loss V2", CVPR 2021 — https://arxiv.org/abs/2011.12885
- "Monte Carlo DropBlock for Modelling Uncertainty in Object Detection", arXiv 2108.03614 — https://arxiv.org/abs/2108.03614
- Andéol et al., "Confident Object Detection via Conformal Prediction and Conformal Risk Control", arXiv 2304.06052 — https://arxiv.org/abs/2304.06052
- "Learning to Calibrate for Reliable Visual Fire Detection", arXiv 2502.09872 — https://arxiv.org/abs/2502.09872
