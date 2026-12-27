# Tài liệu Canh Rừng

[Đề tài và lộ trình ban đầu](de-tai-hoc-may.md) · [Kết quả E15](../reports/e15/README.md) · [Dữ liệu từng thí nghiệm](../reports/README.md) · [Dùng thử](https://canh-rung.pages.dev/)

Mô hình đang dùng là YOLO11n + Beta EDL. E8 quyết định cảnh báo theo ảnh, E7b ước lượng rủi ro của từng hộp. Các mã E trong báo cáo giúp đối chiếu đúng lần thử nghiệm. Chạy các lệnh từ thư mục gốc của dự án.

## Chọn tài liệu theo công việc

| Công việc | Hướng dẫn |
|---|---|
| Nhận bản E16 | [Gói bàn giao và kết luận kỹ thuật](handoff.md) · [Mô hình](diagrams/model.svg) · [Hệ thống](diagrams/system.svg) |
| Cài trên máy mới | [Chọn môi trường cho báo cáo, demo, huấn luyện hoặc pHash](setup.md) |
| Hiểu mô hình | [Kiến trúc và đường đi của dữ liệu](model/architecture.md) · [Ý nghĩa độ bất định](model/uncertainty.md) |
| Chuẩn bị dữ liệu, train lại trên GPU | [Huấn luyện Beta và baseline](model/training.md) |
| Giải thích lựa chọn phương pháp | [Dirichlet, Deep Ensemble và MC-Dropout](model/alternative-methods.md) |
| Tạo lại bảng và biểu đồ | [Đánh giá trên ảnh](evaluation/detection.md) |
| Đo trên video và thiết bị | [Quy tắc cảnh báo](evaluation/video.md) · [Hiệu năng, thời gian gửi tin](evaluation/performance.md) |
| Demo bằng Python hoặc trình duyệt | [Chạy local, webcam và RTSP](deployment/local.md) · [Xuất và kiểm tra ONNX](deployment/onnx.md) |
| Vận hành website | [Cloudflare Pages](deployment/cloudflare.md) · [Telegram, chống trùng và đổi nguồn](deployment/telegram.md) |
| Viết phần thảo luận | [Giới hạn và cách kiểm chứng](limitations.md) |

## Kiểm tra nhanh

Chạy từ thư mục gốc với [môi trường Python](deployment/local.md) và Node.js 24. Cài thư viện web theo [hướng dẫn ONNX](deployment/onnx.md) trước khi chạy bộ kiểm thử JavaScript.

```powershell
python -m src.reporting.generate_report
python -m unittest discover -s tests -v
node --test "tests/web/test_*.*js"
```

Lệnh đầu dùng [thư viện phân tích và số liệu có sẵn](evaluation/detection.md), không chạy suy luận. Hai lệnh sau kiểm tra các nhóm sau.

| Thư mục | Nội dung |
|---|---|
| `tests/model/` | Beta EDL, các lớp EDL dùng chung, suy luận, chỉ số detector và khôi phục huấn luyện |
| `tests/risk/` | Rủi ro theo hộp và ảnh, hiệu chỉnh và ngưỡng cảnh báo |
| `tests/video/` | Chỉ số theo clip và chính sách cảnh báo theo thời gian |
| `tests/deployment/` | Web local, ONNX, đóng gói website và thiết lập Telegram giả lập |
| `tests/reporting/` | Baseline, số liệu hệ thống E13 và báo cáo E15 |
| `tests/web/` | Xử lý trong trình duyệt, lịch sử, hàng đợi và API Telegram giả lập |

Để chạy riêng một nhóm, dùng `python -m unittest discover -s tests/risk -v` hoặc `node --test tests/web/test_detector.mjs`. Tệp `tests/test_paths.py` kiểm tra đường dẫn checkpoint và lệnh tương thích.

Các phép đối chiếu báo cáo baseline dùng `reports/model/baseline/` trong Git. Một số bài cần checkpoint, gói ONNX, bản dựng web hoặc phiên đo cục bộ nên tự bỏ qua nếu thiếu tệp. Chỉ bật `$env:RUN_EDL_INTEGRATION = "1"` trên máy huấn luyện khi cần kiểm tra tích hợp mô hình.

## Tra cứu lệnh cũ

Chạy `python -m` trước tên mô-đun từ thư mục gốc. Cả hai cột đều dùng được với `python -m` và giữ nguyên tham số, thư mục đầu ra. Nếu từng chạy trực tiếp tệp đã di chuyển, hãy đổi sang lệnh mới, ví dụ `python src/run_edl.py --status` chuyển thành `python -m src.training.run_edl --status`.

| Tên cũ | Tên dùng trong mã và tài liệu mới |
|---|---|
| `src.alert_risk` | `src.risk.alert_risk` |
| `src.evaluate_risk` | `src.risk.evaluate_risk` |
| `src.analyze_uncertainty` | `src.evaluation.analyze_uncertainty` |
| `src.evaluate_test` | `src.evaluation.evaluate_test` |
| `src.run_edl` | `src.training.run_edl` |
| `src.run_training` | `src.training.run_baseline` |
| `src.train_baseline` | `src.training.train_baseline` |
| `src.train_edl` | `src.training.train_edl` |
| `src.setup_telegram` | `src.deployment.setup_telegram` |
| `src.run_e9` | `src.deployment.local_server` |
| `src.run_e10` | `src.video.benchmark` |
| `src.run_e11a` | `src.video.compare_policies` |
| `src.e11c_export` | `src.deployment.export_onnx` |
| `src.run_e11c` | `src.deployment.verify_onnx` |
| `src.run_e11d` | `src.deployment.build_site` |
| `src.run_e13` | `src.reporting.system_metrics` |
| `src.run_e15` | `src.reporting.generate_report` |

`src/legacy_cli/` chỉ duy trì lệnh chạy. Khi cập nhật mã Python, dùng các mô-đun mới ở bảng trên và đổi `src.e8_runtime` thành `src.runtime`, `src.video_metrics` thành `src.video.metrics`.

## Tệp cục bộ trong `runs/`

Từ 27/12/2026, thư mục làm việc và các tệp lưu trữ được tách riêng. Git không đồng bộ nội dung này sang máy khác.

| Đường dẫn | Nội dung |
|---|---|
| `baseline/`, `proposed/`, `test_evaluation/` | Trọng số và kết quả huấn luyện, đánh giá |
| `uncertainty_analysis/`, `e7/`, `e8/` | Dự đoán gốc và dữ liệu hiệu chỉnh |
| `e10/ready20/`, `e11a/`, `e13/` | Video đã rà nhãn, kết quả phát lại và phiên đo thiết bị |
| `e11c/`, `e11d/site/` | Đầu vào ONNX và trang web đã dựng |
| `e16/` | ZIP bàn giao riêng cho nhóm và mã SHA-256. Bản đã giải nén có ảnh, video trong `e16/samples/` |
| `archive/` | Kết quả E8b–E8e, E11e, E12b, E14 và nhật ký E15 |
| `backups/` | Bản kiểm kê và các bản sao lưu cục bộ. `pre_src.zip`, `pre_src_layout.zip` và `pre_tests_root.zip` ghi lại các mốc trước khi dọn mã nguồn, kiểm thử và thư mục gốc |

Dùng `python -m src.video.benchmark --check --device cpu` để kiểm tra bộ 20 clip. Xem [cách giải nén và dùng bộ video khác](evaluation/video.md).

## Tra cứu lịch sử

Bản tổ chức lại E15 ngày 26/12/2026 giữ mã mô hình ở `src/`, công cụ dữ liệu ở `src/data_tools/`, hiệu chỉnh ở `src/risk/`, giao diện và ONNX ở `src/web/`. [Mục lục báo cáo](../reports/README.md) liệt kê các bảng, hình và cách tra lại tệp trung gian theo đường dẫn cũ. Các tệp huấn luyện lớn nằm trong `data/` và `runs/` trên máy nhóm.

Dùng `git show 6cead5c:docs/e15.md` để xem bảng đường dẫn trước khi gộp tài liệu. Dùng `git show 8c60360:src/run_e8e.py` để xem ví dụ về mã đã dừng. Bản sao `runs/backups/pre_cleanup.zip` chỉ có trên máy dọn mã và chứa cả các script E1 chưa từng commit.

Khi thay đổi hướng nghiên cứu, ghi ngày, phần bị ảnh hưởng và cách kiểm chứng. Giữ thông tin về lỗi đã xác nhận cùng thí nghiệm liên quan.
