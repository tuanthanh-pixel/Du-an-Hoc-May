# Du-an-Hoc-May

**Mô hình phát hiện sớm khói và cháy rừng dựa trên YOLO và Uncertainty-aware Learning**.

Dự án nghiên cứu phát hiện khói/lửa rừng từ ảnh hoặc video, đồng thời ước lượng độ bất định để xử lý các trường hợp dễ nhầm với mây, sương mù hoặc bụi.

## Canh Rừng

[Dùng thử trên trình duyệt](https://canh-rung.pages.dev/) · [Kết quả E15 và biểu đồ](reports/e15/README.md) · [Tài liệu](docs/README.md) · [Số liệu gốc](reports/README.md)

**E16 · Bàn giao nhóm** — [Nhận và kiểm tra gói ZIP](docs/handoff.md) · [Sơ đồ mô hình](docs/diagrams/model.svg) · [Sơ đồ hệ thống](docs/diagrams/system.svg) · [Đóng góp và giới hạn của EDL](docs/handoff.md#đọc-kết-quả)

YOLO11n + Beta EDL phát hiện khói và lửa. E8 quyết định cảnh báo theo ảnh. E7b tính rủi ro từng hộp. Trên tập test D-Fire đã lọc, recall cảnh báo đạt 95,91% và tỷ lệ báo giả trên ảnh nền là 2,17%. Website xử lý tại trình duyệt khi mở thẻ và cấp nguồn video.

## Cài trên máy mới

Xem [hướng dẫn cài đặt](docs/setup.md) để chọn môi trường báo cáo, CPU, GPU hoặc pHash. Nếu chỉ cần tái lập E15, dùng Python 3.10 trong PowerShell tại thư mục gốc. Dữ liệu tổng hợp đã có trong Git.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/report.txt
.\.venv\Scripts\python.exe -m src.reporting.generate_report
```

## Chạy từ thư mục gốc

Bản Python cần [môi trường đầy đủ](docs/setup.md#demo-python-và-kiểm-thử) và checkpoint `runs/proposed/yolo11n_edl_beta/weights/best.pt` của nhóm. Cấu hình đã khóa ở `reports/e8/demo.json` và `reports/e7b/demo.json`. Xem [hướng dẫn local](docs/deployment/local.md).

```powershell
python -m src.deployment.local_server
python -m src.risk.alert_risk --image data/val/images/AoF04430.jpg
```

Mở [localhost:8765](http://127.0.0.1:8765) sau lệnh đầu. Chạy lệnh thứ hai trong terminal khác để kiểm tra một ảnh.

Bản trình duyệt cần Node.js và `runs/e11c/E11c_inputs.zip`. Xem [hướng dẫn dựng web](docs/deployment/onnx.md), [phát hành](docs/deployment/cloudflare.md) và [Telegram](docs/deployment/telegram.md).

```powershell
npm.cmd ci --prefix src/web/browser --ignore-scripts
python -m src.deployment.build_site --build-only
```

## Cấu trúc dự án

| Đường dẫn | Chức năng |
|---|---|
| `src/edl_beta.py`, `src/edl_model.py` | Nhánh Beta và các lớp dùng chung khi đọc checkpoint |
| `src/training/`, `configs/` | Huấn luyện baseline và Beta, lưu tiến độ và khôi phục checkpoint |
| `src/evaluation/` | Phân tích bất định trên validation và đánh giá detector trên test |
| `src/inference.py` | Nạp mô hình, chuẩn hóa kích thước ảnh, lọc hộp bằng NMS và tính IoU |
| `src/data_tools/` | Chuẩn bị D-Fire, xử lý nhãn và chia nhóm pHash |
| `src/risk/`, `src/runtime.py` | Hiệu chỉnh, đánh giá và chạy cảnh báo |
| `src/paths.py` | Đường dẫn dữ liệu chạy thử và trọng số mô hình |
| `src/video/` | Đo trên video và so sánh quy tắc cảnh báo |
| `src/deployment/` | Chạy web local, xuất và kiểm tra ONNX, đóng gói website |
| `src/reporting/` | Tổng hợp hiệu năng E13 và tạo bảng, biểu đồ E15 |
| `src/legacy_cli/` | Giữ các lệnh cũ như `python -m src.run_e9`. Xem [bảng tra lệnh](docs/README.md#tra-cứu-lệnh-cũ) |
| `src/web/ui/`, `src/web/browser/`, `functions/` | Giao diện, ONNX Runtime Web và API Pages |
| `tests/` | Kiểm thử mô hình, rủi ro, video, triển khai, báo cáo và web theo [nhóm chức năng](docs/README.md#kiểm-tra-nhanh) |
| `docs/`, `reports/` | Quyết định kỹ thuật và kết quả từng giai đoạn |
| `data/`, `runs/` | Dữ liệu, trọng số, các gói chuyển máy và đầu ra cục bộ |
| `runs/archive/`, `runs/backups/` | Thử nghiệm đã dừng và bản sao lưu riêng trên máy nhóm |
| `data.yaml`, `yolo11n.pt` | Cấu hình D-Fire và trọng số khởi tạo cục bộ khi huấn luyện |
| `wrangler.toml`, `functions/` | Cấu hình Pages, liên kết D1 và API Telegram |

## Kiểm tra và tái lập

Chạy từ thư mục gốc với [môi trường Python](docs/deployment/local.md) và Node.js 24. Bộ kiểm thử web dùng các thư viện đã cài bằng `npm.cmd ci` ở bước dựng web.

```powershell
python -m unittest discover -s tests -v
node --test "tests/web/test_*.*js"
python -m src.reporting.generate_report
```

Lệnh cuối tạo lại bảng và biểu đồ từ số liệu có sẵn. [Mục lục tài liệu](docs/README.md) ghi các đường dẫn mới và cách tra cứu thử nghiệm đã dừng. Không hiệu chỉnh lại ngưỡng dựa trên kết quả test.
