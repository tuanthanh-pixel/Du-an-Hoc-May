# Chạy Canh Rừng trên máy cá nhân

Bản Python dùng checkpoint của nhóm và hỗ trợ RTSP. Nếu muốn thử trực tiếp ONNX trong trình duyệt, xem [đóng gói bản web](onnx.md). [Cảnh báo Telegram](telegram.md) cần API của bản Pages.

## Chạy tại thư mục gốc

Giữ môi trường Python của E8 với PyTorch, Ultralytics 8.4.239, OpenCV, Pillow, NumPy, pandas, SciPy, scikit-learn và PyYAML. Giao diện dùng FastAPI, Uvicorn và websockets đã có trên máy phát triển. Nếu máy khác thiếu phần web, chạy `python -m pip install fastapi uvicorn websockets`. Các kiểm thử API dùng TestClient của Starlette, cần phiên bản httpx hoặc httpx2 tương thích.

```powershell
python -m src.deployment.local_server --check
python -m src.deployment.local_server
```

Mở [Canh Rừng](http://127.0.0.1:8765) trong trình duyệt. Dừng máy chủ bằng Ctrl+C trong cửa sổ chạy lệnh. Nếu cổng bận, thêm `--port 8766` và đổi cổng trong địa chỉ. Mặc định dùng CPU với tối đa hai luồng tính toán PyTorch. Có thể dùng `--device cuda:0` trên máy hỗ trợ CUDA. Lần mở ảnh đầu cần tải mạng vào bộ nhớ.

### Ba tệp cục bộ đã khóa

| Đường dẫn | Vai trò |
|---|---|
| `runs/proposed/yolo11n_edl_beta/weights/best.pt` | YOLO11n E1 Beta, seed 3407 |
| `reports/e8/demo.json` | Điểm toàn ảnh và ngưỡng E8 |
| `reports/e7b/demo.json` | Rủi ro từng hộp |

Lệnh `--check` kiểm tra nội dung ba tệp bằng SHA-256. Nếu chuyển máy, giữ nguyên đường dẫn tương đối và dùng đúng tệp của nhóm. Mã nguồn tự tìm bốn ảnh mẫu trong `data/val/images/`. Khi thiếu ảnh mẫu, dùng ảnh riêng. Không cần tải toàn bộ D-Fire.

## Thao tác

1. **Ảnh** mở mẫu đầu tiên nếu có. Chọn mẫu khác hoặc kéo thả JPEG, PNG, WebP tĩnh tối đa 16 MiB và 4.096² điểm ảnh. Bật hoặc tắt khung nhận diện để so với ảnh gốc.
2. **Video** mặc định phát liên tục, tắt tiếng. Ứng dụng chờ mẫu đầu tiên để tránh trôi mất đầu clip khi nạp mô hình. Nhấn **Phát** nếu muốn xem ngay. Khi máy bận, ứng dụng bỏ qua mẫu để tránh tồn đọng. Video và webcam dùng khung phân tích có cạnh dài tối đa 1.280 px.
3. **Webcam** chỉ mở sau khi nhấn bật và cấp quyền. **RTSP** dùng nguồn do người chạy máy chủ cấu hình. Nguồn trực tiếp lấy tối đa một mẫu mỗi giây, có thể bỏ qua khung khi máy bận. Nhấn **Dừng** trước khi xem kỹ kết quả cuối.
4. **Lưu ảnh** tải PNG của đúng mẫu đã phân tích gần nhất, kèm hộp nếu bật **Khung nhận diện**. **Tải kết quả JSON** xuất quyết định và tọa độ trên khung đã phân tích. **Nhật ký phiên** lưu tối đa 1.800 kết quả gần nhất trong bộ nhớ trình duyệt. Tải JSON trước khi đổi nguồn hoặc đóng trang. Chỉ số ms đo thời gian xử lý khung trên máy chủ, chưa gồm giải mã tệp, tải trọng số và hiển thị.

### Video MP4 và WebM

- Mở [thẻ Video](http://127.0.0.1:8765/#video), chọn tệp hoặc kéo thả. Với video có sẵn cạnh `data.yaml`, nhấn tên tệp trong **Video trong dự án**. Tải lại trang nếu vừa thêm tệp.
- **Phát liên tục** dùng bộ giải mã của trình duyệt. Chỉ một yêu cầu phân tích tại một thời điểm, lấy mẫu khoảng mỗi giây. Đồng hồ dưới video là vị trí phát. Mốc trên nhãn là thời điểm lấy mẫu. Hộp có thể lệch khi đối tượng di chuyển, được ẩn nếu cũ hơn 1,25 giây. **Tạm dừng** giữ vị trí phát. **Dừng** trở về đúng mẫu đã phân tích và kết thúc phiên đọc.
- Chọn **Phân tích từng giây bằng OpenCV** trước khi mở để xét lần lượt giây 0, 1, 2… Máy chậm có thể mất lâu hơn thời lượng clip. Clip dài 13,56 giây có 14 mẫu. Chế độ này cũng tự bật lại từ đầu nếu trình duyệt không giải mã được. Khi tự chuyển, nhật ký bắt đầu lại.
- OpenCV đọc trực tiếp video trong dự án. Với tệp chọn ngoài dự án, giới hạn 256 MiB, chuyển từng phần 1 MiB đến máy chủ cục bộ và dọn bản sao tạm khi kết thúc. Đặt tệp lớn hơn ở thư mục gốc để dùng OpenCV.
- Nếu thiếu mục video sau khi cập nhật, khởi động lại máy chủ Python và tải lại trang. Có thể chạy riêng bằng `python -m src.deployment.local_server --port 8766` rồi mở [thẻ Video cổng 8766](http://127.0.0.1:8766/#video).

### Cảnh báo hai cấp

Video, webcam và RTSP hiển thị **Cảnh báo ban đầu** ngay khi E8 báo. Nếu ít nhất một trong hai mẫu trước cũng báo, mẫu đang báo chuyển thành **Cảnh báo lặp lại**. Mẫu hiện tại dưới ngưỡng luôn giữ quyết định E8. Ảnh đơn chỉ dùng E8. Tua, phát lại, đổi nguồn hoặc khoảng cách mẫu trên 2 giây sẽ xóa phiếu cũ. Nhật ký giữ cả các đoạn đã xem trước khi tua.

JSON giữ `decision` của E8 và thêm `alert_level`, `recent` (cũ đến mới), `alert_count`, `vote_2of3` và `sample_s` cho nguồn động. Với video, thời gian tính từ đầu clip. Với camera, `sample_s` dùng đồng hồ đơn điệu của trang và `time` là giờ địa phương. [Đối chiếu 534 mẫu E11a](../../reports/video/e11b/README.md) giải thích giới hạn của hai cấp.

### Camera RTSP tùy chọn

Chỉ dùng camera được phép truy cập. Đặt biến môi trường `E9_RTSP_URL` trên máy chạy Python **trước khi khởi động**, ví dụ với nguồn nội bộ không cần mật khẩu.

```powershell
$env:E9_RTSP_URL = "rtsp://camera.local:554/live"
python -m src.deployment.local_server
```

Cần OpenCV hỗ trợ FFmpeg. Máy chủ chỉ nghe trên 127.0.0.1, giữ địa chỉ RTSP bên Python, phục vụ một kết nối camera tại một thời điểm. Giữ thông tin xác thực ngoài Git và tránh chia sẻ nhật ký kết nối chứa URL. Demo không tự lưu kết quả phân tích lên đĩa, gửi Telegram hoặc học lại từ ảnh người dùng.

## Âm báo và lịch sử sự kiện

- Bật **Âm báo** để phát thử hai tiếng bíp. Âm thanh mặc định tắt. Nút **Thử cảnh báo** mở một tin minh họa, không ghi lịch sử và chỉ phát âm khi đang bật.
- Với video hoặc webcam, cảnh báo đầu tiên tạo sự kiện. Lần đầu chuyển sang cảnh báo lặp lại cập nhật cùng sự kiện bằng khung hình mới, kèm điểm ảnh, confidence, Beta u và rủi ro sai E7b. Nhấn vào sự kiện để xem chi tiết và tải ảnh JPEG. Ảnh tĩnh chỉ tạo mục lịch sử.
- **Tải JSON** trong phần sự kiện xuất thông tin tối đa 30 sự kiện đang hiển thị. Ảnh được tải riêng. Nhật ký phiên E11b vẫn xuất kết quả từng mẫu và đặt lại khi đổi nguồn.
- Mặc định dữ liệu mới chỉ nằm trong thẻ đang mở. Bật **Lưu ảnh trên thiết bị** để giữ sự kiện mới và ảnh qua các lần mở trang bằng IndexedDB. Chỉ bật nếu được phép lưu hình ảnh. Có thể xem lại tối đa 30 sự kiện đã lưu trên cùng trình duyệt và địa chỉ website. Tắt tùy chọn không xóa dữ liệu cũ. Nhấn **Xóa** và xác nhận để xóa lịch sử trong thẻ này lẫn bản lưu của website trên trình duyệt này.
- Đóng trang sẽ dừng phân tích. Không dựa vào bản demo làm kênh báo cháy duy nhất.

Xem [cách gộp sự kiện và đo số đợt báo](../evaluation/video.md) và [quy tắc gửi khi đổi nguồn](telegram.md).

## Giải thích khi trình bày

- E8 xét ảnh khi có ứng viên từ 0,01. Điểm ảnh từ 0,6950797158 trở lên dẫn tới **Cảnh báo**. Điểm thấp hơn dẫn tới **Cần kiểm tra**. **Không có ứng viên** vẫn có thể là một lần bỏ sót.
- Hộp hiển thị từ 0,25. E8 có thể cảnh báo khi chưa có hộp hiển thị. Độ tin cậy là điểm YOLO. Bất định là Beta u, tăng khi bằng chứng yếu. Rủi ro sai là ước lượng riêng của E7b. Hai chỉ số này có ý nghĩa khác nhau.
- Kiểm tra ảnh `AoF04430.jpg` với cả [lệnh kiểm tra ảnh](../../src/risk/alert_risk.py) và giao diện. Trên máy CPU hiện tại, E8 cảnh báo với một hộp lửa khoảng 68,9% và một hộp khói khoảng 64,5%. Đây là ví dụ minh họa.
- [Số liệu E8](../../reports/e8/README.md) tính theo ảnh. [E10](../../reports/video/e10/README.md) và [E11a](../../reports/video/e11a/README.md) đánh giá thăm dò trên video ngắn. Chưa có mốc khởi phát để đo độ trễ phát hiện. Không dùng demo làm hệ thống báo cháy duy nhất.

## Kiểm thử nhẹ

```powershell
node --test tests/web/test_temporal.js
python -m unittest discover -s tests/deployment -p test_local_server.py -v
python -m unittest discover -s tests -v
```

Kiểm thử JavaScript dùng Node.js với DOM giả lập, không cần cài gói npm. Ca đối chiếu bỏ qua nếu thiếu CSV E11a. Các ca E9 dùng mạng và camera giả lập. Kiểm tra thêm với thiết bị thật trước buổi trình bày. Không cần huấn luyện lại hay chạy trên tập test.
