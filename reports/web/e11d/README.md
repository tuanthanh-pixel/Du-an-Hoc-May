# E11d · Đối chiếu WebGPU trên trình duyệt với PyTorch

**Chốt bản RGB ngày 26/12/2026, mã `46cecda`.** WebGPU cho cùng quyết định E8 với PyTorch trên **128/128 ảnh**. Cả 128 ảnh đạt mọi giới hạn sai số sau xử lý, tăng từ 126 ảnh ở lượt đầu. Tỷ lệ này đo sự nhất quán giữa hai cách chạy cùng mô hình. Không dùng để suy ra độ chính xác phát hiện cháy.

## Kết quả chung của hai lượt

Ảnh validation của E11c, seed 3407, 128 nhóm pHash. Mỗi loại nền, khói, lửa và cả hai có 32 ảnh. Kiểm tra mã băm ONNX và gói E11c, tên và thứ tự ảnh, sau đó tính lại quyết định trùng khớp, chênh lệch từng hộp và số liệu thời gian từ tệp gốc.

| Chỉ số | PyTorch | Trình duyệt |
|---|---:|---:|
| Cảnh báo | 89 | 89 |
| Cần kiểm tra | 19 | 19 |
| Không có ứng viên | 20 | 20 |
| Cảnh báo thiếu hộp hiển thị | 9 | 9 |
| Hộp hiển thị | 226 | 226 |

Số lượng và thứ tự lớp của các hộp trùng nhau trên từng ảnh. Cả 32 ảnh chọn gần ngưỡng, gồm WEB00139, đạt mọi giới hạn. WEB08127 từng lệch u thô ở E11c cũng đạt các tiêu chí sau xử lý của E11d.

| Sai lệch tuyệt đối lớn nhất | Gốc `bdcfcbe` | RGB `46cecda` | Giới hạn |
|---|---:|---:|---:|
| Rủi ro nền E8 | 0,00073918 | 0,000002917 | 0,001 |
| Confidence hộp | 0,03048009 | 0,000003368 | 0,0001 |
| Beta u hộp | 0,00253559 | 0,000002012 | 0,0001 |
| Rủi ro sai E7b | 0,03133117 | 0,000004311 | 0,001 |
| Tọa độ hộp (px) | 3,67646 | 0,001617 | 0,5 |

| Thời gian trên máy nhóm | Gốc | RGB |
|---|---:|---:|
| Trung vị xử lý trong worker | 60,55 ms | 60,10 ms |
| Phân vị 95 trong worker | 119,42 ms | 125,93 ms |
| Trung vị cả đọc và giải mã ảnh | 72,85 ms | 75,15 ms |
| Mẫu đầu, gồm khởi tạo | 950,70 ms | 1.036,50 ms |

Trường `median_ms` của tệp cũ báo 61,5 ms vì lấy giá trị thứ 65 thay vì trung bình hai giá trị thứ 64 và 65. Bảng dùng trung vị tính lại cho cả hai lượt. Chưa đo FPS video, WASM trên 128 ảnh hay tốc độ trên thiết bị khác.

## Hai ảnh vượt giới hạn ở lượt đầu

- **WEB04973.jpg** có hồ sơ màu Display. Confidence hộp khói từ 0,31660 lên 0,34708, rủi ro sai từ 0,45879 xuống 0,42746. Cả hai bên đều báo và hiển thị hai hộp.
- **WEB06028.jpg** có hồ sơ màu Adobe RGB (1998). Confidence lệch tối đa 0,01550, u lệch 0,000814 và rủi ro sai lệch 0,007874. Cả hai bên đều báo và hiển thị ba hộp.

Kiểm tra riêng hai ảnh với cùng ONNX Runtime Web WASM trong Node. Khi dùng RGB giải mã bằng OpenCV, cả hai đạt tiêu chí so với PyTorch. Khi áp dụng hồ sơ ICC sang sRGB bằng Pillow ImageCms trước suy luận, cả hai lại vượt đúng các nhóm giới hạn của lượt WebGPU. Điều này ủng hộ giả thuyết sai khác do chuyển màu. Chưa tái hiện chính xác toàn bộ phép giải mã của trình duyệt.

## Xác nhận bản sửa

Mã `46cecda` dùng chung tùy chọn `colorSpaceConversion: "none"` cho ảnh tĩnh trong ứng dụng và trang đối chiếu. Theo [đặc tả HTML về ImageBitmap](https://html.spec.whatwg.org/multipage/imagebitmap-and-animations.html#dom-imagebitmapoptions-colorspaceconversion), tùy chọn này bỏ qua hồ sơ màu khi giải mã. Không đổi trọng số, ngưỡng E8 hay dung sai kiểm chứng.

Tệp `E11d_results_auto_rgb.json` xác nhận tùy chọn trên, cùng mã băm ONNX và đủ 128 ảnh trên WebGPU. Ngoài thời gian chạy, chỉ WEB04973 và WEB06028 thay đổi đầu ra. Sai lệch confidence lớn nhất so với PyTorch giảm xuống 0 và 0,000000358 tương ứng. Cả hai ảnh đều giữ quyết định cảnh báo và đạt mọi giới hạn. Không còn ảnh vượt dung sai trên bộ đối chiếu này.

## Tệp đối chiếu

- Bản RGB đã chốt · [Kết quả trình duyệt](rgb/webgpu_rgb.json) · [Thống kê tính lại](rgb/metrics.json) · [Theo ảnh](rgb/by_image.csv)
- Lượt đầu · [Kết quả trình duyệt](webgpu_original.json) · [Thống kê tính lại](metrics.json) · [Theo ảnh](by_image.csv) · [Thử nghiệm ICC](icc_probe.json)
- [Hướng dẫn chạy](../../../docs/deployment/onnx.md)
