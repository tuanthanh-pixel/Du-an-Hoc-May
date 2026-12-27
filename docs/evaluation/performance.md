# Đo hiệu năng và thời gian phản hồi

[Hai phiên thiết bị E13](../../reports/web/e13/README.md) · [Mô phỏng đổi nguồn E14](../../reports/web/e14/README.md)

Trang chính đã cập nhật [cơ chế đổi nguồn E14](../deployment/telegram.md). Khi phát lại E13 ngoại tuyến, kịch bản liên tục vẫn dùng quy tắc giữ khoảng chờ cũ để tái lập số liệu.

## Đo một phiên trên máy nhóm

1. Mở [chế độ đo video](https://canh-rung.pages.dev/?e13=1#video) trên máy cần kiểm tra. Nếu không thấy bảng **E13 · Đo hiệu năng**, tải lại bằng Ctrl + F5. Dùng [chế độ WASM](https://canh-rung.pages.dev/?e13=1&device=wasm#video) trong một lượt riêng khi cần đối chiếu.
2. Nếu chỉ đo tốc độ, giữ Telegram mô phỏng. Để đo gửi thật, người vận hành nhập mã riêng trong mục Telegram, kiểm tra nơi nhận và bật **Tự động gửi cảnh báo**. Chỉ bật ảnh nếu được phép chia sẻ. Báo trước cho nhóm khi thử với video. Không chuyển mã cho người nhận file kết quả.
3. Dùng một video nền rồi một video có khói hoặc lửa rõ, ưu tiên video dài ít nhất 30 giây. Phát ở tốc độ 1×, không tua hoặc tạm dừng, giữ thẻ ở phía trước. Đợi trên 30 giây sau lượt gửi gần nhất, kể cả tin thử hoặc từ thiết bị khác. Nút **Thử cảnh báo** chỉ mô phỏng. **Gửi tin thử** trong hộp thoại Telegram là tin thật, được đo riêng.
4. Sau mẫu cuối, đợi API phản hồi. Bấm **Tải E13_results.json** trước khi làm mới hoặc đóng trang. Chỉ cần chuyển tệp đó về `runs/E13_results.json`. Tệp không chứa mã vận hành, tên người nhận, tên video, ảnh hay video. Một tệp chứa tối đa 1.800 mẫu và 1.800 yêu cầu gần nhất trong thẻ.

Tổng hợp một phiên từ thư mục gốc bằng `python -m src.reporting.system_metrics --session runs/E13_results.json`. Đầu ra là `runs/E13_results.summary.json`. Giữ riêng các lượt chạy khác thiết bị. Mỗi lần đổi nguồn hoặc tua mở một đoạn đo mới. Tệp dùng số thứ tự để đối chiếu với thứ tự phát.

## Ý nghĩa số đo

- `worker_ms` đo tiền xử lý, suy luận và hậu xử lý trong worker. `processing_ms` tính từ khi bắt đầu chụp mẫu hoặc gửi ảnh vào luồng xử lý đến khi mã cập nhật kết quả trên trang chạy xong, gồm cả chờ và khởi tạo nếu có. Không đo thời gian điểm ảnh thực sự hiện lên màn hình.
- `observed_hz` là số khoảng giữa các lần lấy mẫu chia cho thời gian thực đã trôi qua, gồm cả tạm dừng. Đây là tần suất phân tích, khác FPS phát video. Chỉ tính với ít nhất hai mẫu. `source_s` dùng thời gian nội dung video hoặc thời gian từ mẫu webcam đầu tiên trong đoạn.
- `cooldown` ghi khi thẻ chặn thông báo. `limited` ghi khi máy chủ trả về giới hạn. `simulation_only` không gửi ra ngoài. Kết quả tổng hợp tách tin thử, cảnh báo chữ và cảnh báo có ảnh. Phân vị thời gian phản hồi thành công chỉ tính `sent` và `sent_photo`. Kiểm tra số lượt trước khi diễn giải p95.
- `request_ms` đo từ lúc chuẩn bị gọi API đến khi trình duyệt nhận và đọc phản hồi. `capture_to_response_ms` bắt đầu từ khung hình xác nhận, gồm tạo ảnh và thời gian API. Cả hai đều kết thúc trước khi có thể xác minh điện thoại hiển thị tin. Muốn đo từ lúc khói xuất hiện cần nhãn thời điểm khởi phát độc lập.

## Tái lập bằng số liệu đã lưu

Từ thư mục gốc, dùng Python 3.10+, Node 24 và các thư viện trong [hướng dẫn ONNX](../deployment/onnx.md). Không cần PyTorch, GPU hoặc khóa bot để phát lại.

```powershell
python -m src.reporting.system_metrics
python -m unittest discover -s tests -p test_e13.py -v
node --test tests/test_e11b.js tests/test_e11d.mjs tests/test_e12.js tests/test_e12b.mjs tests/test_e13.js
```

Lệnh đầu ghi `runs/e13/replay.json`. So sánh với [báo cáo E13](../../reports/web/e13/README.md). Độ trễ gửi thật phải lấy từ phiên trình duyệt. Không trộn số đo cũ với đồng hồ máy đang phát lại.

## Tải trước và hàng đợi khi đổi nguồn

Mở [chế độ đo](https://canh-rung.pages.dev/?e13=1#video), chọn **Tải trước AI**, sau đó phát video. Đợi hết tin chờ rồi tải `E13_results.json`. Lưu tên mới, ví dụ `runs/e13/E13_results_webgpu_new.json`, để giữ nguyên dữ liệu E13.

```powershell
python -m src.reporting.system_metrics --session runs/e13/E13_results_webgpu_new.json
node --test tests/test_e11b.js tests/test_e11d.mjs tests/test_e12.js tests/test_e12b.mjs tests/test_e13.js tests/test_e14.js
python -m unittest discover -s tests -v
python -m src.deployment.build_site --build-only
```

Thời gian `preparation.elapsed_ms` đo từ khi yêu cầu tải trước đến khi worker sẵn sàng. Nếu chọn tệp trước khi chuẩn bị xong, thời gian chờ còn lại có thể nằm trong `processing_ms`. Không cộng hai số đo khi chúng chồng nhau. Thời gian từ khung xác nhận tới phản hồi gồm thời gian xếp hàng. Một cảnh báo có thể có hai yêu cầu nếu lần đầu bị giới hạn. So sánh theo mã mẫu khi đếm sự kiện.
