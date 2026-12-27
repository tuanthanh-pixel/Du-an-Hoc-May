# E8 · Chọn ngưỡng cảnh báo theo nhóm ảnh

Ngày 23/12/2026 · D-Fire, YOLO11n 640 px, seed 3407. Mục tiêu là báo tự động đúng trên ít nhất 90% ảnh có nhãn và giảm tỷ lệ báo giả trên ảnh nền.

**E8 đạt recall 95,91% và FPR 2,17% trên phần test đã lọc.** So với YOLO11n gốc, E8 có ít hơn 20 ảnh nền báo giả và phát hiện đúng ít hơn 13 ảnh dương. Riêng ảnh chỉ có lửa, recall vẫn dưới 90%. Kết quả chưa chứng minh lợi ích riêng của u hoặc ngưỡng theo nhóm trên test.

![So sánh recall và tỷ lệ báo giả giữa validation và test](comparison.png)

## Đánh giá cuối với ngưỡng đã khóa

Tổng cộng 1.272 ảnh dương và 691 ảnh nền. Các phương án cùng nhắm recall 90% khi hiệu chỉnh và có recall thực tế khác nhau. Kết quả dưới đây giữ nguyên ngưỡng đã khóa trước khi đọc kết quả test.

| Phương án | Ngưỡng | Recall thực | Báo giả / 691 | FPR | Recall có hộp đúng hiển thị | Cần kiểm tra |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n gốc | 0,1733 | 96,93% | 35 | 5,07% | 91,67% | 151 |
| E1, chỉ confidence | 0,2216 | 95,68% | 19 | 2,75% | 91,51% | 164 |
| E1, ngữ cảnh bỏ u | 0,6677 | 95,99% | 12 | 1,74% | 91,35% | 168 |
| E6, ngưỡng cũ | 0,6951 | 95,91% | 15 | 2,17% | 91,35% | 166 |
| E8, ngưỡng theo nhóm | **0,6951** | **95,91%** | **15** | **2,17%** | **91,35%** | **166** |

- Với ngưỡng cố định, E8 có 1.220/1.272 ảnh dương báo đúng. Khoảng tin cậy 95% từ 2.000 lượt bootstrap ghép cặp theo nhóm là 94,76–96,94% cho recall và 1,12–3,40% cho FPR. Mỗi lượt giữ nguyên hệ số và ngưỡng. Một seed không phản ánh biến động khi huấn luyện lại.
- So với YOLO11n gốc, FPR giảm 2,89 điểm phần trăm (khoảng 95% từ 1,39 đến 4,42 điểm). Recall giảm 1,02 điểm phần trăm (khoảng giảm từ 0,07 đến 1,96 điểm). Số ảnh báo giả giảm tương đối 57,1%. Đây là kết quả toàn hệ thống ở hai điểm vận hành khác nhau.
- So với E1 chỉ dùng confidence, E8 giảm 4 ảnh báo giả. Khoảng 95% của chênh lệch FPR từ −0,44 đến +1,64 điểm phần trăm. Bỏ riêng u lại cho ít hơn 3 ảnh báo giả so với E8. Không đổi mô hình hay ngưỡng sau khi xem test.
- E8 báo đúng 511/548 ảnh chỉ khói (93,25%), 92/106 ảnh chỉ lửa (86,79%) và 617/618 ảnh có cả hai lớp (99,84%). Trong nhóm có cả hai, chỉ cần một lớp đúng để tính phát hiện ở mức ảnh. Khi yêu cầu đúng theo từng lớp trên mọi ảnh chứa lớp đó, recall của khói là 95,03% và của lửa là 94,34%.
- Trong 52 ảnh không đạt tiêu chí, 26 ảnh thiếu hộp đúng và 26 ảnh có hộp đúng nhưng điểm dưới ngưỡng. Có 15 ảnh dương được báo tự động dù thiếu hộp đúng, đã thuộc nhóm 26 ảnh đầu. Đây là nhóm riêng với 15 báo giả trên ảnh nền. 12 cảnh báo không có hộp vượt ngưỡng hiển thị. Trong 166 ảnh cần kiểm tra có 134 ảnh nền.
- Test sau lọc có tỷ lệ ảnh chứa đồng thời hai lớp cao hơn validation, với 618/1.272 so với 745/1.942 ảnh dương. Không suy diễn rằng triển khai trên video hoặc camera mới cũng đạt recall 95,91%.

## Validation theo năm phần

| Phương án | Recall thực | Ảnh nền báo giả / 1.332 | FPR | Recall có hộp đúng hiển thị | Cần kiểm tra |
|---|---:|---:|---:|---:|---:|
| YOLO11n gốc | 90,01% | 85 | 6,38% | 85,22% | 502 |
| E1, chỉ confidence | 89,80% | 55 | 4,13% | 85,84% | 430 |
| E1, ngữ cảnh bỏ u | 89,24% | 34 | 2,55% | 84,91% | 465 |
| E6, ngưỡng cũ | 89,13% | 26 | 1,95% | 85,07% | 473 |
| E8, ngưỡng theo nhóm | **90,73%** | **31** | **2,33%** | **85,99%** | **431** |

E8 phát hiện đúng 1.762/1.942 ảnh dương. So với E6, E8 thêm 31 ảnh phát hiện đúng và 5 ảnh nền báo giả. So với YOLO11n gốc, E8 giảm 54 ảnh nền báo giả, tương ứng 4,05 điểm phần trăm FPR. Các kết quả này dùng dự đoán ngoài phần học. Validation từng được dùng để chọn checkpoint và thăm dò cấu hình.

- Ở 4/5 phần, recall vượt 90%. Ở phần 0, có nhóm 516 ảnh gần trùng, recall đạt 83,00%. Dù báo tất cả ảnh có ứng viên, trần recall của phần này là 89,85%.
- Recall lớp lửa là 94,72%, lớp khói là 89,43%. Trên riêng 1.014 ảnh chỉ có khói, có 857 cảnh báo đúng. 99 ảnh không có hộp đúng và 58 ảnh có hộp đúng nhưng bị ngưỡng chặn. Trên 183 ảnh chỉ có lửa, các số tương ứng là 165, 7 và 11.
- Trên toàn validation, 107 ảnh không có hộp đúng và 73 ảnh mất do ngưỡng. 18 cảnh báo tự động không kèm hộp hiển thị. Trong 431 ảnh cần kiểm tra có 334 ảnh nền. Các chỉ số theo ảnh không cho biết số báo giả mỗi giờ trên video.
- Bootstrap ghép cặp 2.000 lượt theo nhóm trong từng phần, chọn lại ngưỡng và giữ cố định hệ số hồi quy. 1.586 lượt E8 khả thi trên mọi phần hiệu chỉnh. Khoảng 95% có điều kiện là 88,89–92,45% cho recall và 0,56–5,91% cho FPR. Mức giảm FPR so với YOLO11n gốc có khoảng 95% từ +0,27 đến +7,72 điểm phần trăm. So với E1 chỉ dùng confidence, khoảng từ −0,30 đến +4,90 điểm, còn chứa 0.

## Quy tắc E8

1. Giữ điểm mức ảnh của [E6](../model/e6/README.md) và rủi ro hộp [E7b](../e7b/README.md). Hồi quy logistic ước lượng xác suất ảnh có khói hoặc lửa dựa trên confidence, lớp dẫn đầu, điểm của các hộp khác, số hộp và log u của hộp dẫn đầu. Điểm rủi ro từng hộp chỉ dùng để hiển thị.
2. Một ảnh cần có ứng viên đạt confidence 0,01 để được xét. Ảnh báo tự động được tính đúng nếu có ít nhất một hộp đạt 0,01, đúng lớp và IoU ≥ 0,5. Mẫu số gồm mọi ảnh dương, kể cả ảnh không có hộp. FPR là tỷ lệ ảnh nền có báo tự động. Hộp hiển thị cần đạt 0,25. Ca review được tính riêng. Ảnh dương báo tự động mà thiếu hộp đúng vẫn là trường hợp bỏ sót theo tiêu chí chính.
3. Trên phần hiệu chỉnh, chọn ngưỡng lớn nhất thỏa đồng thời recall theo ảnh ≥ 90% và recall có trọng số ≥ 92%. Mỗi ảnh trong nhóm kích thước n nhận trọng số 1/√n để các cảnh nhiều khung không chi phối toàn bộ ngưỡng. Hai ngưỡng được tính riêng rồi lấy giá trị nhỏ hơn. Nếu một ràng buộc bất khả thi, báo lỗi khi hiệu chỉnh hoặc loại lượt bootstrap và ghi số lượt hợp lệ. Đây là lựa chọn thực nghiệm, không có bảo đảm thống kê đạt 90% trên miền mới.
4. Giữ cách chia nhóm pHash của E6. Khi đánh giá phần j, dùng hai phần kế tiếp theo vòng để hiệu chỉnh và hai phần còn lại để học. Ngoại trừ E6 giữ ngưỡng gốc, các đối chứng đều được hiệu chỉnh theo cùng hai ràng buộc E8. Trong thăm dò đã thử thêm hình học, ngữ cảnh hộp, Neck, thay đổi trọng số học và biên hiệu chỉnh. Chọn giữ đầu vào E6 và biên 2 điểm phần trăm. Tăng thẳng mục tiêu theo ảnh lên 91% cho 38 báo giả và recall 90,68%.
5. Trước lần đánh giá cuối, học trên phần 2, 3, 4 và chọn ngưỡng trên phần 0, 1. Ngưỡng E8 là 0,695080 cho điểm ảnh, tương đương rủi ro nền tối đa khoảng 0,304920. Trong cách chia cuối này ràng buộc không trọng số chặt hơn, nên E6 và E8 có cùng ngưỡng và dự đoán. Cấu hình demo E6 cũ chỉ học trên hai phần, không dùng nó để đối chiếu với mô hình cuối.
6. Chỉ đánh giá một lần sau khi khóa cấu hình. Dùng pHash 64 bit đã lưu, nối mọi cặp có khoảng cách Hamming ≤ 8. Loại cả thành phần liên thông chạm train hoặc validation, kể cả qua ảnh test trung gian. Còn 1.963/4.306 ảnh thuộc 1.945 nhóm. Không thay đổi tập gốc. Một số checkpoint trước đây đã được đánh giá trên toàn bộ test cũ. Đây là kiểm tra trên phần D-Fire đã lọc, chưa xác nhận độc lập theo nguồn, sự kiện hay camera. Không dùng kết quả này để chọn lại ngưỡng.

## Tệp và tái lập

- [Validation](validation.json) và [từng ảnh](validation.csv), [danh sách test đã lọc](clean.csv).
- [Cấu hình và ngưỡng khóa](locked.json), [demo](demo.json), [đánh giá cuối](test.json), [dự đoán cuối](test.csv), [phân tích lỗi theo lớp](errors.json).
- Hai checkpoint cục bộ là `runs/baseline/baseline_yolo11n_ket_qua/best.pt` và `runs/proposed/yolo11n_edl_beta/weights/best.pt`. Dùng CSV E1 của E6 cùng các cache pHash trong `reports/eda/`. Các lệnh tạo dữ liệu yêu cầu đường dẫn mới, dùng `--out` nếu đã có kết quả.

```powershell
python -m src.risk.alert_risk --image data/val/images/AoF04430.jpg
python -m src.risk.report_alerts
```

Lệnh thứ hai chỉ đọc kết quả lưu sẵn để dựng lại biểu đồ và thống kê lỗi. Các bước tạo dữ liệu trên một bản sao mới của môi trường nghiên cứu là

```powershell
python -m src.risk.alert_data
python -m src.data_tools.clean_manifest
python -m src.risk.calibrate_alerts
```

Mã đánh giá cuối nằm trong `src/risk/final_alerts.py`. Để kiểm toán lần chạy đã khóa, ưu tiên dùng các tệp CSV và JSON trong báo cáo. Mọi phiên bản thay đổi sau khi xem test cần một tập đánh giá mới.
