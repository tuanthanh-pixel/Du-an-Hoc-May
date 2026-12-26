# E8e · Thử MC-Dropout với một lượt fine-tune

> Thử nghiệm đã dừng. Các lệnh dưới đây dùng mã ở commit `8c60360` trước khi dọn E15. Xem [kết quả](../reports/e8e/README.md) và [cấu trúc hiện tại](e15.md).

## Chạy trên máy GPU của nhóm

Trong thư mục dự án đã chạy E8b, dùng lại môi trường PyTorch CUDA và Ultralytics 8.4.239. Giữ nguyên D-Fire train/val, `yolo11n.pt`, bảng pHash và baseline seed 3407 trong `runs/baseline/baseline_yolo11n_ket_qua/best.pt`. Nếu thiếu trọng số hoặc bảng pHash, đặt lại `E8b_inputs.zip` cạnh `data.yaml`. Không cần các gói kết quả E8b–E8d.

```powershell
git fetch origin
git switch experiment/e8e
python -m src.run_e8e --check
python -m src.run_e8e
```

Chạy lệnh cuối sau khi kiểm tra thành công. `--check` xác minh dữ liệu, CUDA, cấu trúc đầu phát hiện và tính ngẫu nhiên trên tensor nhỏ. Nếu bị gián đoạn, chạy lại lệnh cuối trên cùng máy. Chương trình tiếp tục từ `runs/e8e/train/weights/last.pt` khi còn trạng thái optimizer, dùng lại kết quả dự đoán đã lưu và không huấn luyện lại khi có ZIP hoàn chỉnh.

**Gửi lại duy nhất `runs/e8e/E8e_results.zip` kể cả khi hiện STOP.** Gói gồm báo cáo, metrics, quyết định từng ảnh, điểm hộp khi tắt Dropout và khi lấy 10 mẫu, cấu hình, lịch sử huấn luyện và checkpoint tốt nhất. Giữ gói ngoài Git. Nếu lỗi, gửi các dòng cuối thông báo và `runs/e8e/state.json` nếu có.

## Tiêu chí đã chốt

Chỉ dùng **mc10, chính sách E** để quyết định. Trên cùng validation, yêu cầu phát hiện đúng ít nhất 1.762/1.942 ảnh dương và báo giả tối đa 31/1.332 ảnh nền. Ít nhất một chỉ số phải tốt hơn E8 và cả năm lượt hiệu chỉnh phải khả thi. Hòa, đánh đổi giữa hai chỉ số hoặc không đạt đều trả về `STOP`. Kết quả 5 và 20 mẫu chỉ dùng phân tích độ nhạy. `CONTINUE` cho phép xem xét kiểm chứng tiếp, không tự huấn luyện thêm hoặc thay demo.

## Phương pháp

- Một lượt 20 epoch từ YOLO11n chuẩn đã học D-Fire, ảnh 640, batch 11, seed 3407, SGD với learning rate ban đầu 0,001. Thêm Dropout2d xác suất 0,1 trước tích chập đầu ra ở ba mức của cả nhánh phân loại và định vị.
- Lúc suy luận, giữ BatchNorm ở chế độ đánh giá. Tái sử dụng đặc trưng ảnh, chỉ bật các lớp Dropout của đầu phát hiện. Lấy 20 mẫu độc lập, dùng các tiền tố 5 và 10 mẫu. Tính trung bình tọa độ và confidence tại cùng vị trí dự đoán trước NMS.
- Ba tín hiệu là độ lệch chuẩn confidence của lớp được chọn, trung bình 1 − IoU so với hộp trung bình và tỷ lệ mẫu có điểm lớp dưới 0,01 hoặc đổi lớp. Tên cột `missing` chỉ tỷ lệ này ở E8e.
- Dùng năm phần pHash như E8, hai phần học hồi quy, hai phần hiệu chỉnh và một phần đánh giá. Tái lấy mẫu ghép cặp 1.000 lần theo nhóm cho cấu hình chính, giữ hệ số hồi quy cố định và chọn lại ngưỡng. Không mở tập test.

## Đọc kết quả

| Ký hiệu | Ý nghĩa |
|---|---|
| baseline / A | Checkpoint gốc, chỉ confidence |
| off / B, D | Sau fine-tune, tắt Dropout, dùng confidence hoặc ngữ cảnh |
| mc5, mc10, mc20 / B | Confidence trung bình |
| C | B thêm bất định |
| D | Confidence trung bình và ngữ cảnh |
| E | D thêm bất định |

So sánh E với D và C với B trên cùng hộp để đo đóng góp bổ sung. Xem thêm recall ảnh chỉ khói, recall có hộp đúng từ 0,25, mAP, FPS và Conditional AUROC. FPS tính từ tiền xử lý đến chọn hộp, không gồm đọc ảnh và hiển thị. Không có lượt fine-tune riêng không Dropout nên chênh lệch với baseline chưa tách được ảnh hưởng của 20 epoch học thêm. Quyết định dùng ước lượng điểm trên validation và cần xác nhận trên dữ liệu độc lập nếu đi tiếp.
