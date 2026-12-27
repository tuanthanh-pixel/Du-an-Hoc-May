# E7b · Dùng ngữ cảnh giữa các hộp để dự đoán lỗi

Ngày 23/12/2026. Thử nghiệm trên D-Fire validation với checkpoint YOLO11n E1 Beta seed 3407, ảnh 640 px. Giữ nguyên 25.679 hộp, 3.274 ảnh, 2.090 nhóm pHash và năm phần đánh giá của [E7](../model/e7/README.md). Chưa dùng test.

## Quyết định cho demo

Dùng **joint_u** để trả về `fp_risk` vì mô hình này xếp hạng tốt nhất trong các phương án đã thử ở vùng hiển thị từ confidence 0,25 và khi so lỗi trên ảnh nền với hộp đúng. Giữ nguyên [E6](../model/e6/README.md) cho quyết định cảnh báo. Không loại hộp bằng điểm rủi ro. Mô hình mới vượt mốc 0,60 theo ước lượng điểm chung, nhưng khoảng tin cậy vẫn bao gồm 0,60. Cần kiểm chứng trên dữ liệu độc lập.

## Khả năng nhận biết hộp sai

Conditional AUROC so sánh từng cặp FP và TP cùng lớp, cùng phần đánh giá, cùng khoảng confidence rộng 0,01. Điểm càng cao càng tốt. Cột E7 là logistic với đặc trưng Neck. Các con số làm tròn đến 4 chữ số.

| Nhóm cặp | Số cặp | 1 − confidence | E7 | spatial | joint | joint_u |
|---|---:|---:|---:|---:|---:|---:|
| Tất cả | 141.040 | 0,5478 | 0,5951 | 0,6517 | 0,6409 | 0,6417 |
| Khói | 35.011 | 0,5553 | 0,5758 | 0,6402 | 0,5863 | 0,5919 |
| Lửa | 106.029 | 0,5453 | 0,6015 | 0,6555 | 0,6589 | 0,6581 |
| Confidence ≥ 0,10 | 15.310 | 0,5269 | 0,5678 | 0,6421 | 0,6522 | 0,6577 |
| Khói, confidence ≥ 0,10 | 3.317 | 0,5399 | 0,5285 | 0,6138 | 0,6382 | 0,6397 |
| Confidence ≥ 0,25 | 6.407 | 0,5174 | 0,5500 | 0,6104 | 0,6302 | 0,6387 |
| FP lấy từ ảnh nền | 6.326 | 0,5662 | 0,5926 | 0,4752 | 0,6973 | 0,7129 |
| Hai ảnh khác nhóm pHash | 134.851 | 0,5468 | 0,5988 | 0,6567 | 0,6447 | 0,6454 |

- **spatial** học nhãn FP trên mọi hộp. Mô hình dùng confidence, lớp, hình học, mức đồng thuận trước NMS và 12 đặc trưng sau NMS. Các đặc trưng mới mô tả số lượng, điểm và độ chồng lấn của các hộp lân cận. Mỗi hộp được loại khỏi tập lân cận của chính nó. Hộp cùng lớp có điểm cao hơn có thể cạnh tranh để ghép với cùng một đối tượng.
- **joint** tách thành hai hồi quy logistic. Mô hình ảnh ước lượng xác suất ảnh có khói hoặc lửa. Mô hình hộp chỉ học trên ảnh có ít nhất một nhãn, ước lượng xác suất hộp đúng khi ảnh dương. Rủi ro hộp sai được ước lượng bằng 1 trừ tích hai xác suất. Mỗi nhánh chỉ dùng thông tin suy luận khi chấm điểm.
- **joint_u** thêm log u của hộp dẫn đầu vào mô hình ảnh và log u của hộp đang xét vào mô hình hộp. Dùng C = 1 cho ảnh và C = 0,1 cho hộp. E7b dùng các hộp từ 0,01 để tính ngữ cảnh. E6 gốc vẫn tính cả điểm phụ từ 0,001.
- Trong thăm dò, thêm Neck vào spatial cho điểm chung 0,6365. Tách riêng bộ phân loại khói và lửa trong joint_u cho 0,6329. Hai thử nghiệm này không được chọn. Các phương án đều dùng cùng validation nên kết quả mang tính thăm dò.

## Độ tin cậy

Học trên bốn phần, chấm phần còn lại, luân phiên năm lượt. Bootstrap ghép cặp 1.000 lượt theo nhóm ảnh trong từng phần, giữ cố định mô hình. Cùng cặp và cùng trọng số cho mọi phương án. Số cặp không phải số mẫu độc lập.

- joint_u đạt 0,6417, khoảng 95% từ 0,5972 đến 0,6785. Mức tăng so với E7 là 0,0465, khoảng từ +0,0122 đến +0,0814. AUROC toàn bộ tăng từ 0,9274 lên 0,9353, Brier giảm từ 0,0612 xuống 0,0558.
- Với khói từ confidence 0,10, mức tăng so với E7 là 0,1112, khoảng từ +0,0358 đến +0,1671. Khi gộp mọi mức confidence của khói, mức tăng chỉ còn 0,0160, khoảng từ −0,0339 đến +0,0870.
- Riêng việc thêm u vào joint tăng 0,0008, khoảng từ −0,0057 đến +0,0076. Chưa đủ bằng chứng rằng u mang thêm thông tin ổn định. Điểm fp_risk là ước lượng lỗi ghép hộp, không đo riêng bất định epistemic.

## Kiểm tra quyết định ở mức ảnh

So E6 với quy tắc dùng giá trị lớn nhất của 1 − fp_risk trong ảnh. Mỗi lượt học lại trên hai phần, dùng hai phần khác để chọn ngưỡng rồi đo trên phần còn lại. Tính recall theo E6 với ít nhất một TP từ confidence 0,01 trong ảnh báo tự động. Giữ nguyên ngưỡng hiển thị 0,25. Cả hai phương pháp dùng cùng ảnh và cùng định nghĩa TP.

| Recall mục tiêu | Quy tắc | Recall thực | Ảnh nền báo giả / 1.332 | FPR |
|---|---|---:|---:|---:|
| 80% | E6 | 76,93% | 9 | 0,68% |
| 80% | Hộp tốt nhất joint_u | 75,80% | 14 | 1,05% |
| 90% | E6 | 89,13% | 26 | 1,95% |
| 90% | Hộp tốt nhất joint_u | 87,38% | 48 | 3,60% |

Ở mục tiêu 90%, chỉ 750/1.000 lượt bootstrap có thể đạt điều kiện hiệu chỉnh ở mọi phần. Khoảng 95% của FPR E6 trừ FPR quy tắc mới từ −3,43 đến +0,19 điểm phần trăm. Kết quả hiện tại chưa ủng hộ việc đổi quy tắc cảnh báo.

## Chạy lại

Từ thư mục gốc, dùng cache `runs/e7/boxes.npz`, CSV E1 `runs/uncertainty_analysis/e1_detection_details.csv` và [điểm E7](../model/e7/scores.csv). Nếu thiếu, xem cách tạo trong báo cáo E6 và E7. Bộ đánh giá kiểm tra sự khớp nhau của các hàng trước khi học. Dùng thư mục đầu ra mới.

```powershell
python -m src.risk.evaluate_context --out runs/e7b
python -m src.risk.alert_risk --image data/val/images/AoF04430.jpg --model reports/model/e6/demo.json
python -m src.risk.alert_risk --image data/val/images/AoF04430.jpg --model reports/model/e6/demo.json --box-model reports/model/e7/demo.json
```

Demo E7b dùng mô hình giữ lại phần 0. Ảnh AoF04430.jpg có fp_risk khoảng 0,1118 cho lửa và 0,1919 cho khói. Ảnh nền AoF02898.jpg vẫn bị báo giả dù fp_risk của hộp khói là 0,4646. Demo chỉ in JSON.

[Chỉ số và các khoảng tin cậy](metrics.json) · [Dự đoán ngoài phần học](scores.csv) · [Hệ số mô hình](demo.json)
