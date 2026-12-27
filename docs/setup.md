# Cài Canh Rừng trên máy mới

Các lệnh dưới đây dùng PowerShell, Python 3.10 x64 và Node.js 24 cho phần web. Nếu đã giải nén [gói E16](handoff.md), bắt đầu ở thư mục chứa `data.yaml`. Để lấy mã nguồn từ GitHub vào thư mục mới, chạy

```powershell
git clone --branch main https://github.com/tuanthanh-pixel/Du-an-Hoc-May.git
cd Du-an-Hoc-May
python --version
```

## Chỉ tạo báo cáo E15

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/report.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.reporting.generate_report
```

Lệnh cuối đọc số liệu đã lưu trong Git, kiểm tra ngưỡng E8 rồi ghi lại ba bảng CSV và ba biểu đồ trong [reports/e15](../reports/e15/README.md). Không cần tải D-Fire, PyTorch hay checkpoint. Phiên bản thư viện nén ảnh có thể làm thay đổi tệp PNG dù từng điểm ảnh vẫn giống nhau.

## Demo Python và kiểm thử

Dùng tiếp `.venv` ở trên hoặc tạo mới bằng `python -m venv .venv`. Chạy cả hai bước cài đặt. Bước đầu chỉ lấy hai gói CPU từ kho PyTorch. Bước sau dùng [requirements.txt](../requirements.txt) để cài các phụ thuộc còn lại từ PyPI, gồm cả bộ báo cáo.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --no-deps torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
& $python -m pip check
npm.cmd ci --prefix src/web/browser --ignore-scripts --no-audit --no-fund
& $python -m unittest discover -s tests -v
node --test "tests/web/test_*.*js"
```

Một số kiểm thử Python gọi Node.js để phát lại cảnh báo. Các bài tích hợp mô hình chỉ chạy khi bật `RUN_EDL_INTEGRATION=1`. Bài cần hiện vật cục bộ sẽ tự bỏ qua nếu thiếu tệp. Kiểm thử Telegram dùng dữ liệu giả lập.

Để dùng các lệnh `python -m ...` ở những trang khác, chọn `.venv\Scripts\python.exe` làm trình thông dịch hoặc thay `python` bằng `& $python` trong cùng cửa sổ PowerShell.

| Mục đích | Tệp cần lấy riêng từ nhóm | Cách kiểm tra |
|---|---|---|
| [Demo Python](deployment/local.md) | `runs/proposed/yolo11n_edl_beta/weights/best.pt` | `& $python -m src.deployment.local_server --check` |
| [Dựng web](deployment/onnx.md) | `runs/e11c/E11c_inputs.zip` | `& $python -m src.deployment.build_site --build-only` |
| [Đánh giá video](evaluation/video.md) | Các clip và nhãn trong `runs/e10/ready20/`, checkpoint Beta | `& $python -m src.video.benchmark --check --device cpu` |

Git bỏ qua `data/` và `runs/`. Chỉ dùng checkpoint do nhóm xác nhận. Không cần token Telegram hay đăng nhập Cloudflare khi kiểm thử.

## Máy huấn luyện

Tạo môi trường riêng cho GPU. Lần huấn luyện đã ghi nhận dùng [PyTorch 2.6.0 với CUDA 12.4](../reports/model/edl/edl_experiment_metadata_yolo11n_edl_beta.json). Nếu máy tương thích với bản này, thay bước lấy gói CPU bằng lệnh sau trong môi trường GPU, sau đó cài `requirements.txt` và kiểm tra GPU.

```powershell
python -m venv .venv-gpu
$gpu = ".\.venv-gpu\Scripts\python.exe"
& $gpu -m pip install --no-deps torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $gpu -m pip install -r requirements.txt
& $gpu -m pip check
& $gpu -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Chỉ tiếp tục [huấn luyện](model/training.md) khi kết quả nhận GPU là `True`. Dùng `& $gpu` thay `python` cho các lệnh huấn luyện. Giữ nguyên danh sách chia tập đã chốt.

## Tính pHash khi thiếu bộ nhớ đệm

Chỉ cần bước này khi tính lại nhóm ảnh, ví dụ [đánh giá E6](../reports/model/e6/README.md) thiếu `reports/eda/train_phash.json`. Môi trường chính dùng `opencv-python` cho YOLO. Tạo môi trường riêng cho `opencv-contrib-python` vì cả hai cùng cung cấp mô-đun `cv2`.

```powershell
python -m venv .venv-phash
$phash = ".\.venv-phash\Scripts\python.exe"
& $phash -m pip install -r requirements/phash.txt
& $phash -m pip check
& $phash -c "import cv2; print(hasattr(cv2, 'img_hash'))"
```

Khi đã có ảnh và nhãn validation cùng CSV dự đoán E1, chạy `& $phash -m src.risk.evaluate_risk --out runs/e6_replay` với thư mục đầu ra mới. Không chia lại tập dữ liệu để tái lập E15.
