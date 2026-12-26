# E13 · Từ quyết định YOLO đến thông báo

Ngày 26/12/2026 · YOLO11n Beta EDL, seed 3407, E8 khóa tại 0,6950797158, E7b hiển thị rủi ro từng hộp. Không huấn luyện, chọn lại ngưỡng hay đọc lại tập test. [Mở chế độ đo](https://canh-rung.pages.dev/?e13=1#video) · [Hướng dẫn](../../docs/e13.md) · [Kết quả từng clip](replay.json).

## Phát lại 534 mẫu trong 20 clip

Dùng quyết định ở khoảng 1 Hz từ [E11a](../e11a/risk_export/frames.csv), chạy đúng mã E11b và E12 với đồng hồ video ở 1×. Các lượt độc lập tái lập đầy đủ [số đếm E12](../e12/replay.json). Một thông báo trong bảng là một lần đủ điều kiện tại trình duyệt. Lượt phát lại không gọi Telegram.

| Điều kiện trước bước xác nhận lặp lại | Clip dương có thông báo / 12 | Clip nền có thông báo / 5 | Số thông báo trên clip dương | Số thông báo trên nền |
|---|---:|---:|---:|---:|
| E8 hiện tại | 11 | 2 | 12 | 2 |
| E8 và có hộp hiển thị | 9 | 2 | 10 | 2 |
| E8 và có hộp hiển thị với rủi ro sai ≤ 0,50 | 9 | 2 | 11 | 2 |

Ba clip chưa gán nhãn được tách riêng. Với E8, nhóm này có 2 thông báo. Tổng 20 clip có 315 mẫu báo, 20 sự kiện, 17 lần đạt mức lặp lại và 16 thông báo. Hai clip nền báo giả là video_001 và video_002. Chỉ có 106,39 giây nền nên chưa thể ước lượng đáng tin cậy tỷ lệ báo giả theo giờ.

**Giữ E7b để hỗ trợ người xem đánh giá.** Yêu cầu có hộp hiển thị làm mất thông báo ở video_009 và video_010. So với yêu cầu có hộp, thêm ngưỡng rủi ro giữ nguyên số clip nền báo giả và làm lùi thông báo đầu ở video_006 từ 1,001 lên 10,010 giây. Bộ lọc ngắt đợt ở clip này, tạo thêm một thông báo. E7b kết hợp nhiều đặc trưng nên phép so sánh này không tách riêng lợi ích của Beta u.

## Thời gian và ảnh hưởng của khoảng chờ

- Trên 11 clip dương có thông báo, trung vị từ đầu clip đến thông báo đầu là 1,001 giây. Từ lần E8 báo đầu tiên tới thông báo đầu, trung vị 1,001 giây, p95 4,004 giây và tối đa 6,006 giây. Hai mốc có thể thuộc các đợt khác nhau.
- Video_010 báo lần đầu tại 46,013 giây và đủ điều kiện ở 48,015 giây. Video_016 không có cảnh báo, được tính trong mẫu số 12 và loại khỏi phân vị thời gian. Toàn bộ clip dương đã có khói hoặc lửa khi bắt đầu. Chưa có dữ liệu về độ trễ từ khởi phát.
- Khi ghép 20 clip theo thứ tự video_001 đến video_020, không có thời gian nghỉ, đặt lại phiếu nhưng giữ khoảng chờ 30 giây của thẻ, chỉ 7/12 clip dương còn thông báo. Video_008, 009, 012 và 014 bị chặn thêm. Đây là một kịch bản phụ thuộc thứ tự. D1 còn giới hạn chung giữa các thẻ, chưa mô phỏng tranh chấp nhiều người gửi.

## Tốc độ trên máy nhóm

Tính lại từ [128 ảnh WebGPU RGB](../e11d/rgb/by_image.csv) và [534 mẫu video PyTorch trên RTX 3050 Laptop](../e11a/risk_export/metrics.json). Đơn vị ms. Phân vị nội suy tuyến tính, gồm cả mẫu đầu.

| Phép đo | Trung vị | p95 | Lớn nhất |
|---|---:|---:|---:|
| Ảnh WebGPU, bên trong worker | 60,10 | 125,93 | 198,00 |
| Ảnh WebGPU, gồm đọc và giải mã | 75,15 | 150,37 | 1.036,50 |
| Video PyTorch, suy luận | 87,79 | 95,76 | 1.928,36 |
| Video PyTorch, đọc và suy luận | 389,24 | 765,47 | 2.067,39 |

WebGPU trùng quyết định với PyTorch trên 128/128 ảnh đối chiếu. Mẫu đầu video_006 có thời gian suy luận lớn nhất. Hai môi trường dùng dữ liệu khác nhau. Bảng không đo tốc độ video trên website.

## Xác minh phát hành

Bản [Pages 0d5199d5](https://0d5199d5.canh-rung.pages.dev/) từ commit `f595e7a`. [Đối chiếu HTTPS](checks.json) khớp 18/18 tệp, API từ chối yêu cầu thiếu mã vận hành. Người vận hành đã xác nhận nhận được tin ở E12b. E13 kiểm thử gửi bằng phản hồi giả lập. Chưa đo thời gian Telegram phản hồi trên thiết bị thật và chưa đo thời gian hiện thông báo trên điện thoại.
