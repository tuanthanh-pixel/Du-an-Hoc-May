# E7 · Học cách nhận biết hộp dự đoán sai

Ngày 23/12/2026, demo chuyển sang [E7b](../../e7b/README.md). Lệnh bên dưới chọn lại mô hình E7 dùng Neck để tái lập kết quả cũ.

Ngày 23/12/2026. Phân tích chỉ dùng validation, chạy lại checkpoint YOLO11n E1 Beta trên 3.274 ảnh, kích thước 640, CPU. Không cập nhật trọng số YOLO.

## Kết quả

Ở cùng lớp, khoảng confidence và phần đánh giá, đặc trưng từ Neck giúp xếp hạng dự đoán sai tốt hơn so với chỉ dùng confidence. Conditional AUROC đạt 0,5951, dưới mốc 0,60 của dự án. Riêng lớp lửa đạt 0,6015. Thêm điểm u của Beta không cải thiện kết quả.

| Điểm dự đoán FP | Conditional AUROC | Khói | Lửa | Khi confidence ≥ 0,10 | AUROC toàn bộ |
|---|---:|---:|---:|---:|---:|
| 1 − confidence | 0,5478 | 0,5553 | 0,5453 | 0,5269 | 0,9292 |
| u của Beta | 0,5204 | 0,5687 | 0,5045 | 0,5412 | 0,9134 |
| Hồi quy theo confidence và lớp | 0,5478 | 0,5553 | 0,5453 | 0,5269 | 0,9289 |
| Thêm hình học và mức đồng thuận | 0,5833 | 0,5583 | 0,5916 | 0,5606 | 0,9297 |
| Thêm đặc trưng Neck | **0,5951** | **0,5758** | **0,6015** | **0,5678** | 0,9274 |
| Thêm cả Neck và u | 0,5945 | 0,5755 | 0,6008 | 0,5667 | 0,9274 |

- So với 1 − confidence, mô hình có Neck tăng 0,0473. Khoảng 95% ghép cặp từ +0,0025 đến +0,0880. Khi chỉ xét confidence ≥ 0,10, mức tăng là 0,0410 với khoảng từ −0,0096 đến +0,0792. Tín hiệu yếu hơn trong vùng quan trọng cho quyết định thực tế.
- Thêm u vào mô hình Neck thay đổi −0,00064, khoảng 95% từ −0,00211 đến +0,00063. Không đủ bằng chứng quy lợi ích cho u.
- Chỉ số có điều kiện tăng nhưng AUROC toàn bộ giảm nhẹ. Brier của mô hình Neck là 0,0612 so với 0,0583 khi chỉ có hình học, đồng thuận, confidence và lớp. Không suy ra rằng điểm hộp đã hiệu chuẩn tốt hoặc sẽ giảm báo động giả ở mức ảnh.
- Chưa có tập độc lập hay nhiều seed cho thí nghiệm này. Không dùng kết quả để tuyên bố đạt yêu cầu trên camera rừng thực tế.

## Cách đo

1. Dùng NMS của E1 với confidence 0,001, IoU 0,7 và tối đa 300 hộp. Lấy 25.679 hộp từ confidence 0,01, gồm 3.910 TP và 21.769 FP. Ghép đúng lớp, IoU ≥ 0,5 theo confidence giảm dần. Mỗi ground truth nhận tối đa một TP. Không đo các đối tượng YOLO bỏ sót bằng AUROC này.
2. Mô hình logistic học nhãn FP trên bốn phần và dự đoán trên phần thứ năm. Dùng cùng nhóm pHash và năm phần như E6, hệ số điều chuẩn C = 0,1. Biến cơ sở gồm logit confidence, lớp và tương tác. Nhóm hình học gồm tâm, log chiều rộng và chiều cao chuẩn hóa, số lượng và tổng điểm ủng hộ của các anchor trước NMS có IoU ≥ 0,5. Nhóm Neck dùng vector tại anchor sinh hộp, tách riêng kênh của từng mức độ phân giải. Nhóm cuối thêm log u.
3. Ghép mọi cặp FP và TP cùng lớp, cùng phần đánh giá và cùng khoảng confidence rộng 0,01. Tính tỷ lệ điểm rủi ro của FP cao hơn TP, hòa tính 0,5. Gộp theo số cặp, với 141.040 cặp gồm 35.011 cặp khói và 106.029 cặp lửa. Chỉ 15.310 cặp có confidence ≥ 0,10. Các cặp có thể dùng chung ảnh và hộp. Bootstrap 1.000 lần theo nhóm ảnh trong mỗi phần, giữ cố định mô hình, seed 3407. Mỗi cặp nhận tích số lần xuất hiện của hai ảnh. Khoảng tin cậy chỉ phản ánh biến động lấy mẫu theo cách này.
4. Không so trực tiếp với điểm theo 10 khoảng phân vị trong phân tích E1 cũ. Chênh lệch confidence trong khoảng vẫn còn, vì vậy luôn báo đối chứng 1 − confidence trên cùng cặp. Phân tích E7 mang tính thăm dò sau khi đã xem kết quả E1.

## Tái lập và demo

Từ thư mục gốc, dùng môi trường YOLO hiện có và thư viện ở [E6](../e6/README.md). Tệp đặc trưng trong runs/e7/boxes.npz đã được lưu cục bộ. Chỉ chạy dòng đầu khi cần tạo tệp mới. Dùng --out khi muốn lưu vào đường dẫn khác và --cache khi đọc tệp đó.

```powershell
python -m src.risk.box_features --device cpu --batch 8
python -m src.risk.evaluate_boxes --out runs/e7/eval
python -m src.risk.alert_risk --image data/val/images/AoF04430.jpg --model reports/model/e6/demo.json --box-model reports/model/e7/demo.json
```

Demo dùng mô hình Neck của phần 0 để trả fp_risk cho từng hộp hiển thị. Điểm này ước lượng khả năng hộp sai theo phép ghép đã nêu. beta_u là đầu ra bất định Beta gốc. Quyết định cảnh báo vẫn do E6 thực hiện. Chưa sử dụng E7 để loại hộp hay chặn cảnh báo. Trên AoF04430.jpg của phần 0, điểm fp_risk của lửa và khói lần lượt khoảng 0,1683 và 0,1820, khớp đánh giá theo lô đến 6 chữ số thập phân.

[Chỉ số và khoảng tin cậy](metrics.json) · [Điểm từng hộp](scores.csv) · [Hệ số mô hình demo](demo.json)
