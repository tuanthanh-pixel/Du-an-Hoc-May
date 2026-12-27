# Vận hành và phát hành Canh Rừng trên Cloudflare Pages

[Trang chính](https://canh-rung.pages.dev/) · [Bản phát hành E14 đã kiểm tra](../../reports/web/e14/README.md) · [Hướng dẫn ONNX](onnx.md)

Dự án Pages `canh-rung` dùng Direct Upload. `main` là nhánh phát hành trên Pages. Thao tác đẩy mã lên GitHub không tự cập nhật website. Phần tĩnh nằm ở `runs/e11d/site/`. Lệnh phát hành chạy từ thư mục gốc để Wrangler nhận cả `functions/` và `wrangler.toml`. Kiểm tra liên kết D1 và [cấu hình Telegram](telegram.md) khi dùng tính năng gửi thật.

## Trình diễn


1. Mở [Canh Rừng](https://canh-rung.pages.dev/#video). Bấm **Tải trước AI** để tải mô hình và khởi tạo bộ xử lý. Lần đầu tải khoảng 34 MiB. Có thể chọn tệp ngay. Nếu trình duyệt không bật tiết kiệm dữ liệu, mở hộp chọn tệp cũng bắt đầu chuẩn bị AI.
2. Chờ nhãn **AI · WebGPU** hoặc **AI · WASM**. Tải trước không chạy dự đoán, không yêu cầu camera và không gửi ảnh. Kết quả đầu tiên vẫn có thể mất thời gian biên dịch trên GPU.
3. Bấm khung rừng hoặc nút chọn tệp. Với video, trang khóa nút phát và thanh tua đến khi xử lý xong khung đầu. Có thể dừng hoặc đổi chế độ trong lúc chờ.
4. Telegram mặc định mô phỏng. Khi cần gửi thật, làm theo [hướng dẫn Telegram](telegram.md). Bật gửi ảnh riêng nếu được phép.

## Phạm vi xử lý

Mở trang bằng HTTPS, chọn ảnh, video hoặc bật webcam và cấp quyền camera. Khi phân tích lần đầu, trình duyệt tải mô hình và thư viện. Trang ưu tiên WebGPU và có thể chuyển sang WASM. Có thể [chọn WASM trực tiếp](https://canh-rung.pages.dev/?device=wasm).

Trang tĩnh vẫn truy cập được khi máy triển khai tắt. Thiết bị của khách chạy AI trong lúc mở trang. Đóng tab sẽ kết thúc phiên. Tệp ONNX và hệ số rủi ro được tải công khai. Ảnh và video được xử lý tại thiết bị. Khi bật gửi thật, trình duyệt chuyển dữ liệu cảnh báo tới API. Chỉ gửi ảnh khi người vận hành bật tùy chọn riêng. RTSP, OpenCV phía máy chủ và trang đối chiếu 128 ảnh chỉ có ở bản cục bộ tương ứng.

## Cập nhật phiên bản

Tại thư mục gốc, dùng gói E11c đã kiểm tra và môi trường theo [hướng dẫn E11d](onnx.md). Trên máy đã đăng nhập Wrangler với hồ sơ `canh-rung`, chạy các lệnh sau để dựng và kiểm tra.

```powershell
npm.cmd ci --prefix src/web/browser --ignore-scripts --no-audit --no-fund
python -m src.deployment.build_site --build-only
node --test tests/test_e11b.js tests/test_e11d.mjs tests/test_e12.js tests/test_e12b.mjs tests/test_e13.js tests/test_e14.js
python -m unittest discover -s tests -p test_e11d.py -v
wrangler.cmd pages project list --profile canh-rung
```

Kiểm tra danh sách tệp trước khi phát hành. Chỉ đưa `runs/e11d/site` lên Pages. Không đưa cả `runs/`, gói ZIP, ảnh validation, checkpoint PyTorch hay thông tin đăng nhập lên web.

```powershell
wrangler.cmd pages deploy runs/e11d/site --project-name canh-rung --branch main --profile canh-rung
```

Sau mỗi lần cập nhật, kiểm tra trang chính, loại nội dung WASM và mã SHA-256 của mô hình so với `config.json`. Nếu cần khôi phục, chọn bản phát hành trước trong mục Deployments của dự án Pages.
