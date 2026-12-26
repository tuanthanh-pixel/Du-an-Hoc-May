# E11c · Đối chiếu YOLO11n Beta EDL giữa PyTorch và ONNX

**Có thể chuyển sang thử nghiệm trình duyệt E11d.** Trên 128 ảnh validation, ONNX Runtime CPU giữ nguyên 128 quyết định E8, số hộp và thứ tự lớp của 226 hộp hiển thị. Có 127/128 ảnh đạt toàn bộ tiêu chí kỹ thuật đã đặt trước. Giữ nguyên giới hạn sai số và ghi nhận một ngoại lệ ở đầu ra thô.

## Phạm vi kiểm tra

Mã `14ce1fe`, seed 3407, ảnh 640 × 640, ONNX FP32 opset 17, 10.913.933 byte. Hai mạng cùng dùng tiền xử lý, NMS, E8 và E7b bằng Python. So sánh quyết định giữa hai cách chạy cùng một mô hình. Tỷ lệ khớp 100% không phải độ chính xác phát hiện cháy. Chưa kiểm tra mã JavaScript, trình duyệt, tốc độ hoặc độ ổn định khi chạy video.

Mỗi nhóm nền, khói, lửa và cả hai có 32 ảnh. 128 ảnh thuộc 128 nhóm pHash khác nhau. Trong đó có 4 ảnh demo, 32 ảnh chọn gần ngưỡng E8 và 92 ảnh chọn ngẫu nhiên. Cả 32 ảnh gần ngưỡng đều khớp quyết định. Không dùng tập test hay điều chỉnh ngưỡng.

| Trạng thái | PyTorch | ONNX Runtime |
|---|---:|---:|
| Cảnh báo | 89 | 89 |
| Cần kiểm tra | 19 | 19 |
| Không có ứng viên | 20 | 20 |
| Trong số cảnh báo, không có hộp hiển thị | 9 | 9 |

Có 86 ảnh có hộp hiển thị, gồm tổng cộng 78 hộp khói và 148 hộp lửa. Sai số tuyệt đối lớn nhất dưới đây được tính trên các giá trị có mặt ở cả hai đầu ra.

| Đại lượng | Sai lệch lớn nhất | Giới hạn |
|---|---:|---:|
| Tọa độ thô (px) | 0,004349 | 0,1 |
| Confidence thô | 0,0000126362 | 0,0001 |
| **Beta u thô** | **0,0001018941** | **0,0001** |
| Beta p thô | 0,0000509620 | 0,0001 |
| Rủi ro nền E8 | 0,0000026035 | 0,001 |
| Tọa độ hộp hiển thị (px) | 0,001456 | 0,5 |
| Confidence hộp hiển thị | 0,0000020266 | 0,0001 |
| Beta u hộp hiển thị | 0,0000002682 | 0,0001 |
| Rủi ro sai E7b | 0,0000020535 | 0,001 |

## Ngoại lệ WEB08127.jpg

Chạy lại riêng ảnh này bằng PyTorch 2.6.0 CPU và ONNX Runtime 1.23.2 tái hiện đúng sai lệch cực đại. Vị trí 8154 (đánh số từ 0), kênh khói, có u lần lượt 0,34624648 và 0,34634838. Confidence khói khoảng 0,00215 ở cả hai mạng. Vị trí này dưới ngưỡng ứng viên 0,01 và bị NMS loại ở cả hai bên. Danh sách 24 vị trí được NMS giữ lại trùng nhau.

Hai bên cùng báo khói, có một hộp hiển thị với confidence khoảng 0,64431. Sai lệch u của hộp đó chỉ 2,24 × 10⁻⁸. Không có cơ sở từ mẫu này để đổi ngưỡng hoặc huấn luyện lại. E11d cần kiểm tra lại chính ảnh này, các ảnh sát ngưỡng và cả 9 cảnh báo không có hộp.

## Dữ liệu và kiểm chứng

- [Quy trình chạy](../../../docs/deployment/onnx.md), [thông số và số liệu gốc](metrics.json), [toàn bộ đầu ra hai bên sau xử lý](comparisons.json), [đối chiếu theo ảnh](by_image.csv), [kiểm tra vị trí 8154](probe_WEB08127.json).
- Đã kiểm tra CRC hai ZIP, mã băm mô hình, checkpoint, cấu hình E8/E7b và 128 ảnh. Đã đối chiếu lại danh sách chọn ảnh, quyết định, sai lệch sau xử lý và tổng hợp từ từng bản ghi. ZIP chỉ lưu cực đại sai lệch đầu ra thô cho từng ảnh. Chỉ chạy lại hai mạng trên ảnh ngoại lệ.
- SHA-256 của `runs/e11c/E11c_results.zip` là `ec9b16dbe36d9dc09ad65552e7a64c670f93f9bd4b3dd7eb909806b1b4798528`.
