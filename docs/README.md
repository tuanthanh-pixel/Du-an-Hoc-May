# Tài liệu Canh Rừng

[Đề tài và lộ trình ban đầu](de-tai-hoc-may.md) · [Kết quả E15](../reports/e15/README.md) · [Dữ liệu từng thí nghiệm](../reports/README.md) · [Dùng thử](https://canh-rung.pages.dev/)

Mô hình đang dùng là YOLO11n + Beta EDL. E8 quyết định cảnh báo theo ảnh, E7b ước lượng rủi ro của từng hộp. Các mã E trong báo cáo giúp đối chiếu đúng lần thử nghiệm. Chạy các lệnh từ thư mục gốc của dự án.

## Chọn tài liệu theo công việc

| Công việc | Hướng dẫn |
|---|---|
| Hiểu mô hình | [Kiến trúc và đường đi của dữ liệu](model/architecture.md) · [Ý nghĩa độ bất định](model/uncertainty.md) |
| Chuẩn bị dữ liệu, train lại trên GPU | [Huấn luyện Beta và baseline](model/training.md) |
| Giải thích lựa chọn phương pháp | [Dirichlet, Deep Ensemble và MC-Dropout](model/alternative-methods.md) |
| Tạo lại bảng và biểu đồ | [Đánh giá trên ảnh](evaluation/detection.md) |
| Đo trên video và thiết bị | [Quy tắc cảnh báo](evaluation/video.md) · [Hiệu năng, thời gian gửi tin](evaluation/performance.md) |
| Demo bằng Python hoặc trình duyệt | [Chạy local, webcam và RTSP](deployment/local.md) · [Xuất và kiểm tra ONNX](deployment/onnx.md) |
| Vận hành website | [Cloudflare Pages](deployment/cloudflare.md) · [Telegram, chống trùng và đổi nguồn](deployment/telegram.md) |
| Viết phần thảo luận | [Giới hạn và cách kiểm chứng](limitations.md) |

## Kiểm tra nhanh

```powershell
python -m src.run_e15
python -m unittest discover -s tests -v
```

Lệnh đầu dùng [thư viện phân tích và số liệu có sẵn](evaluation/detection.md), không chạy suy luận. Bộ kiểm thử tự bỏ qua các ca thiếu tệp cục bộ hoặc chưa bật tích hợp mô hình. Xem [kiểm thử web](deployment/cloudflare.md) cho phần JavaScript.

## Tệp cục bộ trong `runs/`

Từ 27/12/2026, thư mục làm việc và các tệp lưu trữ được tách riêng. Git không đồng bộ nội dung này sang máy khác.

| Đường dẫn | Nội dung |
|---|---|
| `baseline/`, `proposed/`, `test_evaluation/` | Trọng số và kết quả huấn luyện, đánh giá |
| `uncertainty_analysis/`, `e7/`, `e8/` | Dự đoán gốc và dữ liệu hiệu chỉnh |
| `e10/ready20/`, `e11a/`, `e13/` | Video đã rà nhãn, kết quả phát lại và phiên đo thiết bị |
| `e11c/`, `e11d/site/` | Đầu vào ONNX và trang web đã dựng |
| `archive/` | Kết quả E8b–E8e, E11e, E12b, E14 và nhật ký E15 |
| `backups/` | Ba ZIP trước khi dọn mã, tài liệu, báo cáo cùng bản kiểm kê cục bộ |

Dùng `python -m src.run_e10 --check --device cpu` để kiểm tra bộ 20 clip. Xem [cách giải nén và dùng bộ video khác](evaluation/video.md).

## Tra cứu lịch sử

Bản tổ chức lại E15 ngày 26/12/2026 giữ mã mô hình ở `src/`, công cụ dữ liệu ở `src/data_tools/`, hiệu chỉnh ở `src/risk/`, giao diện và ONNX ở `src/web/`. [Mục lục báo cáo](../reports/README.md) liệt kê các bảng, hình và cách tra lại tệp trung gian theo đường dẫn cũ. Các tệp huấn luyện lớn nằm trong `data/` và `runs/` trên máy nhóm.

Dùng `git show 6cead5c:docs/e15.md` để xem bảng đường dẫn trước khi gộp tài liệu. Dùng `git show 8c60360:src/run_e8e.py` để xem ví dụ về mã đã dừng. Bản sao `runs/backups/pre_cleanup.zip` chỉ có trên máy dọn mã và chứa cả các script E1 chưa từng commit.

Khi thay đổi hướng nghiên cứu, ghi ngày, phần bị ảnh hưởng và cách kiểm chứng. Giữ thông tin về lỗi đã xác nhận cùng thí nghiệm liên quan.
