# E6 · Ước lượng rủi ro cảnh báo ở mức ảnh

Ngày 23/12/2026. Phân tích thăm dò trên D-Fire validation với YOLO11n E1 Beta, seed 3407. Giữ nguyên checkpoint và điểm hộp của YOLO. Chưa đánh giá trên tập test sạch.

## Kết quả chính

Với ngưỡng nhắm đến recall 90%, số ảnh nền báo giả giảm từ 52 xuống 26 khi dùng mô hình ngữ cảnh có u. Recall đạt 89,13%. Khoảng tin cậy cho mức giảm FPR còn chứa 0. Chưa có đủ bằng chứng để kết luận rằng nhánh Beta tự nó cải thiện cảnh báo hoặc hệ thống đạt yêu cầu recall 90%.

| Quy tắc báo động | Mục tiêu | Recall thực | Báo giả / 1.332 | FPR | Recall có hộp đúng hiển thị | Precision hộp hiển thị |
|---|---:|---:|---:|---:|---:|---:|
| Confidence cao nhất | 80% | 76,52% | 19 | 1,43% | 74,82% | 70,05% |
| Confidence và lớp | 80% | 78,32% | 27 | 2,03% | 76,26% | 69,57% |
| Ngữ cảnh | 80% | 75,13% | 10 | 0,75% | 72,76% | 68,21% |
| Ngữ cảnh và u | 80% | 76,93% | 9 | 0,68% | 74,41% | 68,28% |
| Confidence cao nhất | 90% | 88,88% | 52 | 3,90% | 85,07% | 67,87% |
| Confidence và lớp | 90% | 88,47% | 57 | 4,28% | 84,65% | 67,82% |
| Ngữ cảnh | 90% | 87,54% | 31 | 2,33% | 83,68% | 67,99% |
| Ngữ cảnh và u | 90% | 89,13% | 26 | 1,95% | 85,07% | 68,03% |

Ở mục tiêu 90%, E6 chuyển 473 ảnh sang diện kiểm tra, có 11 cảnh báo tự động không kèm hộp đạt ngưỡng hiển thị. Recall trên ảnh chỉ có lửa giảm từ 91,80% xuống 89,07% so với confidence cao nhất. Recall trên ảnh chỉ có khói tăng từ 80,87% lên 81,66%. Cần tính đến chi phí kiểm tra và bỏ sót lửa khi chọn phương án.

### So sánh ở cùng recall

Chọn ngưỡng hồi cứu trên toàn bộ điểm dự đoán ngoài phần học chỉ để đọc đường cong. Các ngưỡng này không được dùng trong demo.

| Recall trên đường cong | Confidence | Confidence và lớp | Ngữ cảnh | Ngữ cảnh và u |
|---|---:|---:|---:|---:|
| 80,02% | 11 | 20 | 8 | 8 |
| 90,01% | 52 | 62 | 27 | 24 |

Các ô là số ảnh nền báo giả. Ở 90,01%, riêng u giảm thêm 3 ảnh so với mô hình ngữ cảnh. Mức giảm FPR là 0,23 điểm phần trăm, khoảng tin cậy 95% từ −0,41 đến +1,26 điểm. Ở 80,02% không có chênh lệch.

## Phương pháp và giới hạn

- 3.274 ảnh gồm 1.942 dương, 1.332 nền. Giữ cả 624 ảnh không có detection. Chia 2.090 nhóm pHash bằng StratifiedGroupKFold, 5 phần không xáo trộn. Nhóm lớn nhất có 516 ảnh. Mỗi lượt giữ một phần đánh giá, hai phần kế tiếp chọn ngưỡng và hai phần còn lại học logistic. Mỗi ảnh được đánh giá đúng một lần. pHash chỉ gần đúng nguồn cảnh. YOLO từng dùng validation để chọn epoch.
- Học xác suất ảnh có khói hoặc lửa khi tồn tại ứng viên. Rủi ro ảnh nền bằng 1 trừ xác suất đó. Biến đầu vào gồm logit confidence cao nhất, lớp, tương tác, confidence cao thứ hai cùng lớp, confidence cao nhất khác lớp, số hộp từ 0,01 và log u của hộp dẫn đầu. Không đưa nhãn hay kết quả TP/FP vào đặc trưng. Brier trên ảnh có ứng viên giảm từ 0,04836 xuống 0,04745 khi thêm u.
- Một ảnh được tính phát hiện đúng nếu báo tự động và có ít nhất một hộp đúng lớp, IoU ≥ 0,5, confidence ≥ 0,01. Hộp này có thể khác hộp dẫn đầu. Ngưỡng ban đầu 0,05 khiến một phần hiệu chỉnh không thể đạt 90%, nên đổi thành 0,01 cho cả bốn mô hình. Ở 0,01 trần recall là 94,49%. Chọn ngưỡng cao nhất đạt mục tiêu trên phần hiệu chỉnh. Phần đánh giá có thể đạt thấp hơn. Ca cần kiểm tra không được tính là báo tự động.
- Chỉ hiển thị hộp từ 0,25. Recall hiển thị yêu cầu có hộp đúng vượt ngưỡng này. Precision hiển thị tính trên các hộp được hiển thị của ảnh báo tự động. Đây là giao thức mức ảnh mới, khác cách đặt một ngưỡng trực tiếp cho từng hộp trong báo cáo cũ. Không so trực tiếp FPR giữa hai giao thức.
- Bootstrap ghép cặp theo nhóm trong từng phần, giữ cố định hệ số đã học, chọn lại ngưỡng mỗi lượt. Với mục tiêu 90%, 1.586/2.000 lượt đạt điều kiện hiệu chỉnh trên mọi phần. Khoảng tin cậy có điều kiện trên các lượt khả thi. Mức giảm FPR so với confidence là 1,95 điểm phần trăm, khoảng 95% từ −0,19 đến +5,08 điểm. So với ngữ cảnh bỏ u, giảm 0,38 điểm, khoảng từ −0,39 đến +0,67 điểm. Đường cong hồi cứu có 1.999 lượt khả thi. Chưa đo biến thiên khi học lại YOLO bằng seed khác.

## Tái lập

Từ thư mục gốc, dùng Python với numpy, pandas, scipy, scikit-learn (đã chạy 1.7.2) và OpenCV. Cần nhãn validation, danh sách chia tập trong reports/eda và CSV E1. Nếu thiếu cache pHash, cần ảnh validation và OpenCV có img_hash.

```powershell
python -m src.risk.evaluate_risk --out runs/e6
python -m src.risk.alert_risk --image data/val/images/AoF04430.jpg --model reports/model/e6/demo.json
```

Lệnh đánh giá từ chối ghi vào thư mục đã có kết quả. Đổi tham số --out cho lượt sau. Demo cần checkpoint E1 trong runs/proposed/yolo11n_edl_beta/weights/best.pt, PyTorch và Ultralytics tương thích. Demo sử dụng một mô hình thăm dò học ở phần 3 và 4, hiệu chỉnh ở phần 1 và 2, giữ phần 0 để kiểm tra. Lệnh dự đoán chỉ in JSON và không gửi thông báo. Ba trạng thái là alert, review và no_candidate. Không có ứng viên vẫn có thể là bỏ sót.

Nếu máy mới thiếu CSV, chạy lệnh dưới trong thư mục đầu ra mới với checkpoint E1 và ảnh validation, sau đó truyền CSV cho bộ đánh giá.

```powershell
python -m src.evaluation.analyze_uncertainty --edl-beta runs/proposed/yolo11n_edl_beta/weights/best.pt --out runs/e1_export
python -m src.risk.evaluate_risk --input runs/e1_export/e1_detection_details.csv --out runs/e6_replay
```

[Chỉ số và khoảng tin cậy](metrics.json) · [Dự đoán theo ảnh](predictions.csv) · [Hệ số và ngưỡng demo](demo.json) · [Bản thăm dò trước khi tách điểm hộp](../edl/de-xuat-uoc-luong-rui-ro.md)
