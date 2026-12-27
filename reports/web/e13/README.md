# E13 · Từ quyết định YOLO đến thông báo

Ngày 26/12/2026 · YOLO11n Beta EDL, seed 3407, E8 khóa tại 0,6950797158, E7b hiển thị rủi ro từng hộp. Không huấn luyện, chọn lại ngưỡng hay đọc lại tập test. [Mở chế độ đo](https://canh-rung.pages.dev/?e13=1#video) · [Hướng dẫn](../../../docs/evaluation/performance.md) · [Kết quả từng clip](replay.json).

## Phát lại 534 mẫu trong 20 clip

Dùng quyết định ở khoảng 1 Hz từ [E11a](../../video/e11a/risk_export/frames.csv), chạy đúng mã E11b và E12 với đồng hồ video ở 1×. Các lượt độc lập tái lập đầy đủ [số đếm E12](../e12/replay.json). Một thông báo trong bảng là một lần đủ điều kiện tại trình duyệt. Lượt phát lại không gọi Telegram.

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

Tính lại từ [128 ảnh WebGPU RGB](../e11d/rgb/by_image.csv) và [534 mẫu video PyTorch trên RTX 3050 Laptop](../../video/e11a/risk_export/metrics.json). Đơn vị ms. Phân vị nội suy tuyến tính, gồm cả mẫu đầu.

| Phép đo | Trung vị | p95 | Lớn nhất |
|---|---:|---:|---:|
| Ảnh WebGPU, bên trong worker | 60,10 | 125,93 | 198,00 |
| Ảnh WebGPU, gồm đọc và giải mã | 75,15 | 150,37 | 1.036,50 |
| Video PyTorch, suy luận | 87,79 | 95,76 | 1.928,36 |
| Video PyTorch, đọc và suy luận | 389,24 | 765,47 | 2.067,39 |

WebGPU trùng quyết định với PyTorch trên 128/128 ảnh đối chiếu. Mẫu đầu video_006 có thời gian suy luận lớn nhất. Hai môi trường dùng dữ liệu khác nhau. Bảng không đo tốc độ video trên website.

## Đối chiếu hai phiên video trên trình duyệt

Ngày 26/12/2026 · [Máy cá nhân chạy WASM](wasm_session.json) và [máy nhóm chạy WebGPU](webgpu_session.json). Cả 293 mẫu khớp khi phát lại quyết định qua quy tắc E11b và E12 theo thứ tự thật của từng phiên. Hai tệp không mất bản ghi do giới hạn lưu trữ. Không dùng tên tệp để suy ra thiết bị.

| Chỉ số | WASM | WebGPU |
|---|---:|---:|
| Đoạn phát / số mẫu | 5 / 138 | 6 / 155 |
| Xử lý một mẫu, trung vị | 748,25 ms | 75,50 ms |
| Xử lý một mẫu, p95 | 785,31 ms | 99,60 ms |
| Mẫu đầu của phiên | 2,680 s | 9,837 s |
| Trung vị bên trong worker | 731,90 ms | 63,90 ms |
| Mẫu/giây, gồm khởi động | 0,906 | 0,886 |
| Mẫu/giây, bỏ khoảng đầu mỗi đoạn | 0,947 | 0,940 |
| API xác nhận gửi ảnh / yêu cầu | 4/4 | 5/5 |
| Thẻ chặn do chờ | 1 | 2 |
| Từ lúc chuẩn bị gọi API đến phản hồi, trung vị | 2,524 s | 2,748 s |
| Từ khung xác nhận đến phản hồi, trung vị | 3,303 s | 2,833 s |

Tính phân vị trực tiếp trên các mẫu của mỗi phiên, gồm mẫu đầu. Trung vị thời gian xử lý của máy cá nhân gấp 9,91 lần máy nhóm. Tần suất lấy mẫu bằng tổng số khoảng chia cho tổng thời gian giữa các mẫu trong cùng đoạn. Ứng dụng chủ động đợi khoảng một giây theo thời gian nguồn. Trên WebGPU, khoảng đầu dài 9,90 giây theo đồng hồ thực và vị trí video nhảy từ 0 đến 5,44 giây. Cần lưu ý khi demo các clip ngắn. Tệp không cho biết nguyên nhân cụ thể của thời gian khởi động.

### Kiểm tra thứ tự và tính tương đồng

Tệp phiên không lưu mã định danh video. Bảng ghép dự kiến theo mốc cuối đã lấy mẫu và chuỗi quyết định chỉ dùng để giải thích, không dùng để tính mức đồng thuận từng khung.

| Đoạn WASM | Đoạn WebGPU có thể tương ứng | Mốc cuối WASM / WebGPU (giây) | Số mẫu báo WASM / WebGPU |
|---|---|---|---|
| 1 | 1 | 28,48 / 28,74 | 0 / 0 |
| 2 | 3 hoặc 2 | 28,34 / 27,65 hoặc 22,43 | 6 / 6 hoặc 6 |
| 3 | 5 | 40,12 / 40,20 | 31 / 31 |
| 4 | 6 | 17,91 / 18,45 | 18 / 18 |
| 5 | 4 | 25,53 / 25,32 | 25 / 25 |

Đoạn 2 và 3 của WebGPU đều báo ở năm mẫu đầu và mẫu thứ tám. Có thể một đoạn được phát lại. Giữ cả hai trong bảng chính. Khi loại riêng đoạn 2 hoặc đoạn 3, trung vị WebGPU lần lượt là 75,70 và 75,90 ms. Chênh lệch tốc độ vẫn lớn. Do khác máy, thời điểm lấy mẫu và có thể khác nội dung, chưa thể quy toàn bộ chênh lệch cho WebGPU hoặc so sánh độ chính xác giữa hai phiên.

### Gửi cảnh báo

Cả 9 yêu cầu gửi ảnh đều được API xác nhận. Ba lần bị chặn ở trình duyệt không tạo yêu cầu. Trên WebGPU, mẫu 126 và 139 cách thông báo trước khoảng 27,59 và 21,37 giây. Trường hợp thứ hai xảy ra sau khi chuyển đoạn. Bước tiếp theo nên kiểm tra cách xử lý cảnh báo mới trong 30 giây chờ. Thứ tự phát ảnh hưởng đến số lần bị chặn. Số đo phản hồi không bao gồm thời gian điện thoại hiển thị tin.

Tái lập bảng chi tiết bằng `python -m src.reporting.system_metrics --session runs/e13/E13_results_gpu.json --out reports/web/e13/webgpu_session.json`. SHA-256 tệp phiên WebGPU là `91efbb18fe538290404e2df7737f52b5d937e3fe452432cb9dbc5a85e919ccb8`.

## Xác minh phát hành

Bản [Pages 0d5199d5](https://0d5199d5.canh-rung.pages.dev/) từ commit `f595e7a`. [Đối chiếu HTTPS](checks.json) khớp 18/18 tệp, API từ chối yêu cầu thiếu mã vận hành. Kiểm thử tự động dùng Telegram giả lập. Phiên dưới đây dùng API thật.

## Phiên video thực tế trên máy cá nhân

Ngày 26/12/2026 · [Tổng hợp phiên WASM](wasm_session.json) từ tệp cục bộ `runs/e13/E13_results.json`. Cả 138 mẫu đều dùng WASM. Không có bản ghi bị loại do giới hạn bộ nhớ. Đối chiếu quyết định theo thời gian với E11b và E12 khớp cả 138 mẫu.

| Đoạn theo thứ tự phát | Mẫu | Mẫu báo | Mẫu/giây | API xác nhận kèm ảnh | Thẻ chặn do chờ |
|---|---:|---:|---:|---:|---:|
| 1 | 28 | 0 | 0,865 | 0 | 0 |
| 2 | 28 | 6 | 0,925 | 1 | 0 |
| 3 | 39 | 31 | 0,925 | 2 | 0 |
| 4 | 18 | 18 | 0,904 | 0 | 1 |
| 5 | 25 | 25 | 0,909 | 1 | 0 |

Tần suất chung đạt 0,906 mẫu/giây, tính trên 133 khoảng lấy mẫu trong 146,724 giây, bỏ khoảng nghỉ giữa các đoạn. Thời gian xử lý mỗi mẫu có trung vị 748,25 ms và p95 785,31 ms. Mẫu đầu mất 2.679,6 ms. Cả 137 mẫu sau đều dưới 1 giây.

Telegram xác nhận 4/4 yêu cầu cảnh báo kèm ảnh. Trung vị từ lúc chuẩn bị gọi API đến phản hồi là 2,524 giây. Từ lúc lấy khung hình xác nhận đến phản hồi là 3,303 giây, dao động 3,055–3,632 giây. Chưa đo thời gian điện thoại hiển thị tin. Bốn lượt gửi chưa đủ để ước lượng độ tin cậy dài hạn.

Mẫu 97 ở đoạn thứ tư đủ phiếu sau khoảng 22,19 giây kể từ thông báo trước, vẫn trong khoảng chờ 30 giây. Thẻ không gọi API cho đợt này. Tệp thiếu nhãn thật và mốc khởi phát nên chỉ dùng để đánh giá vận hành.

Tái lập bảng bằng `python -m src.reporting.system_metrics --session runs/e13/E13_results.json --out reports/web/e13/wasm_session.json`. SHA-256 tệp phiên gốc là `e14b6f9f479f82a81747312109f9481beb4ad79a7a0b640cf2a2cf7bd572ed1f`.
