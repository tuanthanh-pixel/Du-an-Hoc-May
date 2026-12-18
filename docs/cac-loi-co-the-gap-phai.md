# Rủi ro kỹ thuật và cách kiểm chứng

**Dự án:** Phát hiện sớm khói và cháy rừng bằng YOLO và ước lượng độ bất định (EDL).

> Các mục dưới đây là rủi ro dự kiến và hướng xử lý cần thử nghiệm, không phải lỗi đã xác nhận trong dự án. Chỉ chuyển thành lỗi đã gặp khi có lần chạy, kết quả và cách kiểm chứng cụ thể.

## 1. Tích hợp EDL với Ultralytics

- **Rủi ro:** Thay đổi detection head hoặc loss để xuất thêm uncertainty có thể ảnh hưởng kích thước tensor, giải mã dự đoán, NMS, validation, metric và xuất ONNX. Chi tiết phụ thuộc phiên bản Ultralytics và cách tích hợp.
- **Hướng xử lý:** Không sửa trực tiếp mã trong `site-packages`. Phát triển phần mở rộng trong mã dự án hoặc một nhánh riêng, ghi lại phiên bản thư viện và các thay đổi. Kiểm tra lần lượt forward, loss, validation, NMS và xuất/chạy ONNX trước khi huấn luyện đầy đủ.
- **Lưu ý:** Softplus thường được dùng để biến evidence thành giá trị không âm trong một số cách xây dựng EDL; không thể chỉ thay Sigmoid bằng Softplus rồi mặc định có mô hình EDL hợp lệ. Cần xác định loss, cách tính uncertainty và đường xử lý dự đoán cho phù hợp. Giữ nguyên nhánh hồi quy hộp là một phương án thử nghiệm, không phải yêu cầu bắt buộc.
- **Đặc điểm YOLO11:** Detect không có objectness riêng. Phần mở rộng trong dự án giữ BCE của YOLO (nhãn chất lượng) trên mọi anchor, áp dụng EDL trên anchor dương, dùng belief mass làm điểm lớp cho NMS và giữ vacuity/xác suất lớp hậu nghiệm làm dữ liệu phụ. Cần kiểm chứng hành vi này trên checkpoint thật trước khi diễn giải như cải thiện giảm báo động giả.

## 2. Ảnh hưởng của EDL và KL Divergence đến chất lượng phát hiện

- **Rủi ro:** Trọng số KL không phù hợp có thể làm giảm chất lượng phân loại hoặc phát hiện. Mức ảnh hưởng lên Recall, mAP và uncertainty phụ thuộc loss, dữ liệu và lịch huấn luyện.
- **Hướng xử lý:** Có thể thử KL annealing, tăng dần trọng số KL theo epoch. Ví dụ dưới đây chỉ là điểm bắt đầu để khảo sát, không phải giá trị đã được xác nhận cho dự án:

  ```text
  lambda_t = min(1.0, epoch / 50)
  ```

- **Kiểm chứng:** So sánh với baseline và các lịch/trọng số KL khác trên cùng cách chia dữ liệu. Báo cáo Recall, mAP, calibration/uncertainty và kết quả trên mẫu khó; không kết luận chỉ từ loss huấn luyện.

## 3. Bỏ sót khói nhỏ ở khoảng cách xa

- **Rủi ro:** Khói chiếm ít pixel sau khi đổi kích thước ảnh có thể khó phát hiện. Mức độ ảnh hưởng cần đo trên bộ dữ liệu và camera mục tiêu; không mặc định mọi khói nhỏ đều dưới 1% diện tích ảnh.
- **Hướng thử nghiệm:** So sánh nhiều kích thước đầu vào (chẳng hạn 640, 960 hoặc 1280) nếu bộ nhớ và tốc độ cho phép. Có thể đánh giá thêm head P2 (stride 4) hoặc SAHI trên ảnh độ phân giải cao.
- **Kiểm chứng:** Đo Recall/AP theo kích thước đối tượng, tốc độ suy luận và bộ nhớ trên cùng tập đánh giá. Chỉ giữ giải pháp nếu cải thiện có ý nghĩa trong giới hạn phần cứng triển khai.

## 4. Nhầm khói với sương mù và rò rỉ dữ liệu

- **Rủi ro:** Khói giai đoạn đầu có thể giống sương mù, mây hoặc bụi trong ảnh; cần có mẫu âm tính khó và tập đánh giá phù hợp để định lượng báo động giả.
- **Rủi ro rò rỉ:** Các khung hình gần nhau từ cùng video/sự kiện hoặc ảnh trùng/gần trùng có thể xuất hiện ở cả train và test, làm kết quả đánh giá lạc quan.
- **Hướng xử lý dữ liệu:** Ưu tiên chia theo video, địa điểm hoặc sự kiện trước khi trích/chia khung hình. Dùng hash ảnh để tìm ảnh trùng hoặc gần trùng hỗ trợ kiểm tra, không thay thế thông tin nhóm nguồn. Chọn tỷ lệ chia sau khi xem số lượng nhóm độc lập; 70/15/15 chỉ là một phương án.
- **Hướng xử lý cảnh báo:** Có thể dùng xác nhận qua thời gian với ngưỡng confidence và uncertainty. Nếu cần theo dõi đối tượng, đánh giá riêng bộ theo dõi (ví dụ ByteTrack) và cách ghép dự đoán qua các khung. Chọn thời lượng xác nhận theo FPS, độ trễ chấp nhận được và tính chất camera; không suy ra số giây cố định chỉ từ 3–5 khung hình.

## 5. Giới hạn GPU và gián đoạn phiên huấn luyện

- **Rủi ro:** Huấn luyện nhiều epoch, độ phân giải cao hoặc mô hình lớn có thể vượt bộ nhớ/thời lượng phiên hay giới hạn tài nguyên của môi trường dùng chung. Thời gian và tốc độ thực tế còn phụ thuộc phần cứng, batch size, dữ liệu và pipeline.
- **Hướng xử lý:** Bắt đầu với cấu hình nhỏ, đo bộ nhớ và thời gian mỗi epoch rồi tăng dần. Lưu checkpoint và cấu hình thí nghiệm ở nơi còn truy cập được sau khi phiên kết thúc; thử khôi phục từ checkpoint trước khi chạy dài. Với Ultralytics, xác nhận hành vi của `save_period`, `project` và `resume` trên đúng phiên bản đang dùng. Lưu trực tiếp vào ổ đám mây có thể chậm hoặc gián đoạn, nên kiểm tra khả năng ghi/đọc lại.
- **Kiểm chứng triển khai:** Đo FPS/độ trễ trên thiết bị đích, với kích thước ảnh và toàn bộ pipeline dự kiến. Không coi 25–30 FPS là bảo đảm nếu chưa đo.

## Ghi nhận lỗi đã xác nhận

Khi phát sinh lỗi mới, bổ sung ngày, môi trường/phiên bản, bước tái hiện, kết quả thực tế, cách sửa và cách kiểm chứng.

- **2026-12-17 — Validator mặc định trong lúc train EDL (mục 1).** Thiếu `get_validator()` nên vacuity/xác suất hậu nghiệm bị đọc như lớp 2–4. Đã sửa; chi tiết trong [training-edl.md](training-edl.md).
- **2026-12-17 — EDL không học, mAP = 0 sau 100 epoch (mục 1–2).** BCE chỉ trên anchor nền + đạo hàm softplus gần 0 ở logit thấp. Đã sửa bằng BCE với nhãn chất lượng trên mọi anchor.
- **2026-12-18 — EDL kém baseline do assigner (mục 2).** Assigner nhận xác suất Dirichlet ≈ 0,5 khi evidence nhỏ. Đã sửa bằng `sigmoid(logit)`; run sau ngang baseline.
- **2026-12-18 — Rủi ro rò rỉ test vẫn mở (mục 4).** Kết quả test hiện tại dùng toàn bộ tập test, gồm 1.979 ảnh gần trùng train.
