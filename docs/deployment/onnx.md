# Xuất ONNX và kiểm tra bản trình duyệt

Nếu đã có `runs/e11c/E11c_inputs.zip` của nhóm, có thể dựng trang từ thư mục gốc ngay bằng hai lệnh sau. Để đối chiếu 128 ảnh cần thêm gói kết quả E11c. Không phát hành trang kiểm tra hoặc các tệp ZIP.

```powershell
npm.cmd ci --prefix src/web/browser --ignore-scripts --no-audit --no-fund
python -m src.deployment.build_site --build-only
```

[Đối chiếu PyTorch và ONNX](../../reports/web/e11c/README.md) · [Kết quả WebGPU](../../reports/web/e11d/README.md) · [Phát hành](cloudflare.md)

## E11c · Xuất và kiểm tra mô hình

Mục tiêu là đo sai lệch khi thay mạng PyTorch bằng ONNX Runtime CPU. Giữ nguyên xử lý ảnh, NMS, E8 và E7b của ứng dụng hiện tại. Phần E11d bên dưới kiểm tra riêng bản trình duyệt.

### Chạy trên máy của nhóm

Dùng môi trường Python đã chạy E10/E11a. Nếu tạo môi trường mới, cần PyTorch, torchvision, Ultralytics 8.4.239, NumPy, OpenCV, SciPy, scikit-learn, pandas và PyYAML. Bản kiểm tra nhanh dùng Python 3.10.11, PyTorch 2.6.0, NumPy 2.2.6 và ONNX Runtime 1.23.2. Không cần CUDA.

1. Đặt tệp `E11c_inputs.zip` nhận riêng từ nhóm cạnh `data.yaml`. Giữ nguyên tệp ZIP. Không cần tải D-Fire hay giải nén checkpoint.
2. Kiểm tra SHA-256 gói gốc bằng `Get-FileHash .\E11c_inputs.zip`. Giá trị dự kiến là `67E7C3641FC7467F057BAA5E89D0F5FC718033E931338020C4497A9F98A6A157`. Chỉ dùng gói đáng tin cậy.
3. Chạy tại thư mục gốc.

```powershell
python -m pip install onnxruntime==1.23.2
python -m src.deployment.verify_onnx --inputs E11c_inputs.zip
```

4. Gửi lại **`runs/e11c/E11c_results.zip`**. Trong đó có `metrics.json` và `comparisons.json` theo từng ảnh, không có ảnh hay trọng số. Nếu có dòng `Differences detected`, vẫn gửi ZIP để phân tích. Chạy lại với thư mục mới, ví dụ `--out runs/e11c_retry`.

### Dữ liệu và cách đối chiếu

- Chọn 128 ảnh validation từ 128 nhóm pHash, seed 3407, mỗi nhóm nội dung 32 ảnh gồm nền, khói, lửa và cả hai. Ưu tiên bốn ảnh demo, sau đó tám ảnh mỗi nhóm nội dung sát ngưỡng theo CSV validation E8. Chọn ngẫu nhiên phần còn lại. Không đọc test, không hiệu chỉnh lại mô hình. Bộ này dùng kiểm tra chuyển đổi, không ước lượng hiệu năng phát hiện trên dữ liệu mới.
- Đầu vào `images` FP32 [1, 3, 640, 640] RGB chia 255, letterbox OpenCV nền 114. Đầu ra `predictions` FP32 [1, 10, 8400] lần lượt là cx, cy, w, h, confidence hai lớp, u hai lớp và p hai lớp. Trong mỗi cặp, khói đứng trước lửa. Giữ mọi anchor để tính đặc trưng ngữ cảnh E7b.
- Dùng cùng `predict_frame` cho hai mạng. NMS dùng confidence 0,001, IoU 0,7, tối đa 300 hộp. E8 xét từ 0,01 và giữ ngưỡng 0,6950797158083031. Hiển thị từ 0,25. E7b dùng `joint_u`.
- Một ảnh đạt khi quyết định E8, trạng thái báo thiếu hộp, số và thứ tự lớp hộp khớp, đồng thời mọi sai lệch tuyệt đối nằm trong giới hạn của `src/deployment/verify_onnx.py`. Giới hạn là 0,1 px cho tọa độ thô, 0,5 px sau quy đổi, 0,0001 cho confidence, u, p và 0,001 cho rủi ro E8/E7b. Đây là tiêu chí kỹ thuật của E11c. Xem lại từng trường hợp lệch trước khi chuyển sang E11d.

### Xuất lại trên máy có dữ liệu

Cần checkpoint E1 Beta đã khóa, `reports/{e8,e7b}/demo.json`, `reports/e8/validation.csv` và `data/val/images/`. Dùng thư mục đầu ra chưa tồn tại. Gói xuất lại có thể khác mã băm gói gốc.

```powershell
python -m pip install onnx==1.22.0 onnxruntime==1.23.2
python -m src.deployment.export_onnx --out runs/e11c_new
python -m src.deployment.verify_onnx --inputs runs/e11c_new/E11c_inputs.zip --out runs/e11c_new --smoke
python -m unittest discover -s tests/deployment -p test_onnx.py -v
```

Bản ONNX gốc opset 17 có 10.913.933 byte. SHA-256 là `308a7d591c636132fe0c6172f847b86297aa316f06c595ac2894e8d63cdcedea`. Chỉ chia sẻ gói đầu vào trong nhóm. Không đưa ZIP, ảnh validation hoặc checkpoint PyTorch lên website.

## E11d · Kiểm tra trình duyệt

Bản E11d dùng ONNX Runtime Web 1.23.2. JavaScript xử lý từng ảnh trên thiết bị, gồm letterbox 640 px, YOLO11n Beta EDL, NMS theo lớp, quyết định E8 và rủi ro từng hộp E7b. Video và webcam dùng cảnh báo hai cấp E11b. Máy chủ Python chỉ trả tệp tĩnh. Đóng tab để dừng xử lý. RTSP và bộ giải mã OpenCV vẫn dùng ở bản E9.

### Thử trên máy đã chạy E11c

Dùng Python 3.10 trở lên và Node.js có npm. Các lệnh dưới đây chạy từ thư mục gốc trong PowerShell. Cần gói đầu vào E11c gốc tại `E11c_inputs.zip` hoặc `runs/e11c/E11c_inputs.zip` và kết quả đã gửi tại `runs/e11c/E11c_results.zip`. Giữ nguyên hai ZIP. Chương trình kiểm tra SHA-256 của đúng tệp đã đối chiếu.

```powershell
npm.cmd ci --prefix src/web/browser --ignore-scripts --no-audit --no-fund
python -m src.deployment.build_site --verify
```

- Mở [ứng dụng](http://127.0.0.1:8767/) trong Chrome hoặc Edge. Chọn ảnh, video hỗ trợ phát trực tiếp hoặc bật webcam nếu cần. Lần đầu chạy AI phải nạp mô hình và WASM. Nhãn trên cùng hiển thị bộ xử lý đã chọn. Nguồn video 4K có thể bỏ mẫu khi máy bận.
- Mở [đối chiếu 128 ảnh](http://127.0.0.1:8767/verify.html). Bấm **Chạy đủ 128 ảnh**, giữ tab mở và tải **E11d_results_auto_rgb.json** khi hoàn tất. Gửi tệp JSON về nhóm. Giữ riêng kết quả cũ `E11d_results_auto.json`.
- Nếu gặp lỗi GPU hoặc muốn đối chứng CPU, mở [chỉ dùng WASM](http://127.0.0.1:8767/verify.html?device=wasm). Tên tệp là `E11d_results_wasm_rgb.json`. Hậu tố `_quick` chỉ 8 ảnh, gồm hai ảnh ICC, `_partial` chỉ lượt chưa hoàn tất. Dừng máy chủ bằng Ctrl+C.
- Khi gói ZIP nằm ở vị trí khác, dùng `--inputs` và `--results`. Đổi cổng bằng `--port`.

### Đọc kết quả

Từ lần đối chiếu RGB, trang kiểm tra và ứng dụng đều dùng `createImageBitmap` với `colorSpaceConversion: "none"` cho ảnh tĩnh. Mục tiêu là giữ màu đầu vào gần với OpenCV trên ảnh có hồ sơ ICC như WEB04973 và WEB06028. Kết quả có trường `decode`. Video và webcam giữ nguyên. Trung vị với số mẫu chẵn dùng trung bình hai giá trị giữa.

Đối chiếu với nhánh PyTorch trên đúng 128 ảnh E11c, seed 3407, 128 nhóm pHash. Giữ nguyên ngưỡng cảnh báo, số lượng và thứ tự lớp hộp, trạng thái báo thiếu hộp. Giới hạn sai số tuyệt đối là 0,5 px cho tọa độ, 0,0001 cho confidence và Beta u, 0,001 cho rủi ro E8 và E7b. Khi số hoặc lớp hộp không khớp, ghi lỗi thay vì ghép hộp theo chỉ số.

Chỉ so sánh đầu ra sau xử lý. Trình duyệt có thể giải mã JPEG khác OpenCV, nhất là gần ngưỡng. Không dùng bộ này để ước tính độ chính xác nhận diện trên dữ liệu mới. `actual.elapsed_ms` đo thời gian letterbox, suy luận và hậu xử lý trong worker. `total_ms` gồm cả lấy ảnh, giải mã và khởi tạo trong lần đầu.

### Đóng gói độc lập

Chạy `python -m src.deployment.build_site --build-only` để tạo `runs/e11d/site/`. Không cần cài PyTorch, CUDA hay FastAPI. Muốn thử đúng bản tĩnh trên localhost, chạy `python -m src.deployment.build_site` rồi mở cổng 8767. Phiên `--verify` bổ sung bộ kiểm tra trong bộ nhớ máy chủ, không ghi ảnh vào bản tĩnh.

Chỉ thư mục `site/` dành cho bước triển khai tiếp theo. Tệp ONNX trong đó có thể tải xuống nếu công khai. Không đưa toàn bộ thư mục `runs/`, ZIP, checkpoint hoặc ảnh validation lên web. Cần HTTPS hoặc localhost để dùng webcam và các API trình duyệt bảo mật.

### Kiểm thử

```powershell
node --test tests/web/test_temporal.js tests/web/test_detector.mjs
python -m unittest discover -s tests/deployment -p test_build_site.py -v
```

Ca so sánh đặc trưng E7b cần bản tĩnh đã tạo. Kiểm thử đóng gói riêng tư cần hai ZIP gốc và bộ thư viện npm. Các ca mô phỏng webcam và WebGPU không thay thế kiểm tra trên thiết bị thật.
