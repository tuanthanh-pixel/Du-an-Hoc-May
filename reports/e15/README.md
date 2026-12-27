# E15 · Canh Rừng — kết quả và giới hạn

**Giữ YOLO11n + Beta EDL, E8 quyết định cảnh báo, E7b ước lượng rủi ro từng hộp.** Trên 1.963 ảnh D-Fire đã lọc, hệ thống phát hiện đúng 1.220/1.272 ảnh dương và báo giả trên 15/691 ảnh nền. So với YOLO11n gốc, hệ thống giảm 20 báo giả và bỏ sót thêm 13 ảnh dương. Chưa đủ bằng chứng để quy mức giảm báo giả cho riêng EDL.

[Bảng phát hiện đối tượng](detectors.csv) · [Rủi ro hộp](boxes.csv) · [Cảnh báo ảnh](alerts.csv) · [Website](https://canh-rung.pages.dev/)

## 1. Mô hình đang dùng

1. **YOLO11n**, ảnh 640 px, seed 3407, dự đoán vị trí, lớp khói hoặc lửa và confidence. Nhánh Beta học bằng chứng riêng cho mỗi lớp và trả về `u = 2 / (α + β)` của lớp dự đoán. Bằng chứng ít tương ứng với độ bất định cao.
2. **E8** lấy ứng viên từ confidence 0,01. Hồi quy logistic kết hợp confidence, lớp, số hộp, điểm của các hộp cùng và khác lớp cùng `log(u)`. Cảnh báo khi điểm ảnh đạt ngưỡng đã khóa 0,69508. Xem [hệ số đầy đủ](../e8/demo.json).
3. **E7b** dùng đặc trưng từ mạng YOLO, hình học, quan hệ giữa hộp và `u` để ước lượng nguy cơ dự đoán sai. Giao diện giữ confidence gốc, hiển thị hộp từ 0,25 và dùng `fp_risk` để người xem cân nhắc.
4. **Video** lấy mẫu mục tiêu 1 lần/giây. Cảnh báo lặp lại yêu cầu mẫu hiện tại và ít nhất một trong hai mẫu trước cùng báo. Sau ba mẫu yên lặng, đợt cảnh báo kết thúc. [Đổi nguồn E14](../../docs/deployment/telegram.md) xử lý đổi nguồn và xếp hàng tin Telegram trong thời gian chờ.

## 2. Phát hiện đối tượng trên validation

Mỗi dòng lấy epoch có mAP@50–95 cao nhất từ nhật ký cùng seed và kích thước ảnh. Precision cho biết tỷ lệ hộp dự đoán đúng. Recall cho biết tỷ lệ đối tượng thật được phát hiện. mAP tổng hợp chất lượng phát hiện qua nhiều ngưỡng confidence và các mức IoU.

| Mô hình | Epoch | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|
| [YOLO11n](../model/baseline/results.csv) | 76 | 75,79% | 65,68% | 71,73% | 40,19% |
| [Dirichlet](../model/edl/results_yolo11n_edl-3.csv) | 81 | 72,82% | 67,30% | 71,73% | 40,14% |
| [Beta EDL](../model/edl/results_yolo11n_edl_beta.csv) | 76 | 74,36% | 67,15% | 72,38% | 40,41% |

Beta tăng 0,22 điểm phần trăm mAP@50–95 so với baseline. Một lần huấn luyện mỗi cấu hình chưa đủ để kết luận mức tăng ổn định.

## 3. Độ bất định đóng góp gì?

Trong [phân tích E1](../model/edl/uncertainty_analysis_val_e1.json), tương quan Pearson với `1 − confidence` giảm từ **0,99998** với vacuity Dirichlet xuống **0,5070** với Beta u. Hai tín hiệu ít trùng nhau hơn. AUROC của riêng Beta u trong các khoảng confidence chỉ đạt **0,5421**.

[E7b](../e7b/README.md) ghép hộp sai và đúng cùng lớp, cùng phần đánh giá, trong khoảng confidence rộng 0,01. Conditional AUROC đo khả năng xếp hộp sai ở mức rủi ro cao hơn. Mức 0,50 tương ứng ngẫu nhiên. Cách ghép cặp chặt hơn E1 nên cần so sánh trong cùng phép đo.

![Rủi ro hộp trên validation với khoảng tin cậy 95%](boxes.png)

Với 6.407 cặp ở vùng hiển thị, mô hình kết hợp đạt **0,6387** so với **0,5174** khi dùng 1 − confidence. Bỏ riêng u còn **0,6302**. Chênh lệch tính trước làm tròn là **+0,0084**, khoảng tin cậy 95% từ −0,0070 đến +0,0241 qua 1.000 lượt bootstrap. Trên toàn bộ 141.040 cặp, u riêng đạt 0,5204. Phần lớn cải thiện quan sát được vẫn còn khi bỏ u khỏi mô hình rủi ro.

## 4. Quyết định giữ E8 trên validation

Đánh giá ngoài phần học trên 3.274 ảnh, chia 5 phần theo 2.090 nhóm pHash. Mỗi phương án hiệu chỉnh ngưỡng riêng với mục tiêu recall 90%. Một ảnh dương được tính đúng khi có cảnh báo và có hộp đúng từ confidence 0,01. FPR là tỷ lệ ảnh nền có cảnh báo.

![So sánh recall và báo giả trên validation](validation.png)

| Phương án | Đúng / 1.942 | Báo giả / 1.332 | Nhận xét |
|---|---:|---:|---|
| [E8](../e8/README.md) | 1.762 | 31 | Recall 90,73%, FPR 2,33% |
| [E8b D](../alternatives/e8b/README.md) | 1.742 | 41 | Ensemble ba YOLO11n, recall 89,70% |
| [E8c H](../alternatives/e8c/README.md) | 1.745 | 50 | Thêm bất đồng theo nhóm, recall 89,86% |
| [E8d K](../alternatives/e8d/README.md) | 1.798 | 64 | Ngưỡng theo lớp, thêm 36 ảnh đúng và 33 báo giả |
| [E8e MC10 E](../alternatives/e8e/README.md) | 1.712 | 71 | MC-Dropout 10 lượt, recall 88,16% |

E8 có ít báo giả nhất trong các phương án đạt mục tiêu trên biểu đồ. E8b–E8e chỉ được so sánh trên validation. Chưa có đánh giá độc lập các phương án này.

## 5. Kết quả cuối trên ảnh

Từ 4.306 ảnh test, loại các nhóm pHash nối với train hoặc validation, còn 1.963 ảnh thuộc 1.945 nhóm. [Ngưỡng](../e8/locked.json) được khóa trước khi đánh giá. Khoảng tin cậy 95% dưới đây dùng 2.000 lượt bootstrap ghép cặp theo nhóm, giữ nguyên ngưỡng và hệ số.

![Đối chiếu trên tập test đã lọc](test.png)

- **Recall 95,91%** (94,76–96,94%). Trong 52 ảnh bỏ sót, 26 ảnh thiếu hộp đúng và 26 ảnh bị chặn bởi ngưỡng. Nếu yêu cầu hộp đúng được hiển thị, recall còn 91,35%. Riêng ảnh chỉ có lửa đạt 92/106, tức 86,79%.
- **FPR 2,17%** (1,12–3,40%). YOLO11n gốc đạt recall 96,93% và FPR 5,07%. E8 giảm 2,89 điểm phần trăm FPR và giảm 1,02 điểm phần trăm recall.
- **Đối chứng bỏ u** dùng cùng checkpoint Beta và ngữ cảnh, có 1.221 ảnh đúng và 12 báo giả. Phép so sánh này chỉ tách việc đưa u vào quyết định. Nó vẫn giữ ảnh hưởng của nhánh Beta trong huấn luyện. E6 và E8 trùng ngưỡng ở lần đánh giá cuối.

Một số checkpoint từng được đo trên test gốc. Dữ liệu đã lọc vẫn cùng nguồn D-Fire. Giữ nguyên cấu hình và dùng tập độc lập theo sự kiện hoặc camera cho lần kiểm chứng tiếp theo.

## 6. Video và triển khai

- [E11d](../web/e11d/README.md) ghi nhận WebGPU và PyTorch cùng quyết định trên 128/128 ảnh RGB. Đây là kiểm tra tính nhất quán giữa hai môi trường chạy.
- [E13](../web/e13/README.md) phát lại 20 clip. Có thông báo trên 11/12 clip đã có khói hoặc lửa và 2/5 clip nền. Tách riêng 3 clip chưa rõ nhãn. Khi bắt buộc có hộp hiển thị, số clip dương có thông báo giảm xuống 9/12. Với 106,39 giây nền và thiếu mốc khởi phát, chưa thể kết luận về số báo giả mỗi giờ hay độ trễ phát hiện cháy.

| Phiên E13 | Mẫu | Xử lý trung vị | p95 | Mẫu đầu | API nhận ảnh | Từ lấy mẫu tới phản hồi API, trung vị |
|---|---:|---:|---:|---:|---:|---:|
| [WASM](../web/e13/wasm_session.json) | 138 | 748,25 ms | 785,31 ms | 2,680 s | 4/4 | 3,303 s |
| [WebGPU](../web/e13/webgpu_session.json) | 155 | 75,50 ms | 99,60 ms | 9,837 s | 5/5 | 2,833 s |

Hai máy và các đoạn phát khác nhau. Thời điểm điện thoại hiển thị tin chưa được đo. [E14](../web/e14/README.md) phát lại 293 mẫu với Telegram mô phỏng, xếp hàng thành công hai cảnh báo khi đổi nguồn, dự kiến 11 lượt gửi so với 9 lượt thực tế trong E13.

## Tái lập

Chạy `python -m src.reporting.generate_report` từ thư mục gốc. Lệnh kiểm tra mã SHA-256 của cấu hình và danh sách ảnh đã khóa, đối chiếu quyết định, số báo giả và recall từng phương án từ [CSV test](../e8/test.csv), rồi tạo ba bảng CSV và ba hình PNG. Nội dung diễn giải và số liệu vận hành dựa trên các báo cáo đã dẫn. Không cần checkpoint, dữ liệu ảnh hay kết nối Telegram.
