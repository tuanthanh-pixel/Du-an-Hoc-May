# E14 · Kiểm thử tải trước và cảnh báo khi đổi nguồn

Ngày 26/12/2026 · [Canh Rừng](https://canh-rung.pages.dev/) · [Bản Pages f319405b](https://f319405b.canh-rung.pages.dev/) · mã nguồn `808e11d`. Giữ nguyên ONNX, ngưỡng E8, rủi ro E7b và điều kiện lặp lại. [Hướng dẫn vận hành](../../../docs/deployment/telegram.md).

## Phát lại hai phiên E13

Dùng đúng thứ tự mẫu và quyết định từ [hai phiên trên máy cá nhân và máy nhóm](../e13/README.md). Giả định mỗi đoạn là một lần mở nguồn mới. Dùng thời điểm bắt đầu lấy mẫu cộng thời gian xử lý, làm tròn đến ms. Đồng hồ giả lập tiến theo mốc này. Sau mẫu cuối tiếp tục 30 giây để tin đang chờ có thể hoàn tất. Chỉ dùng phản hồi Telegram giả lập thành công, không có thẻ khác cùng gửi.

| Phiên | Số mẫu | E13 đã gửi thật | E14 dự kiến gửi | Mẫu bị chặn khi đổi nguồn được xếp hàng | Mẫu vẫn gộp trong cùng nguồn |
|---|---:|---:|---:|---|---|
| WASM | 138 | 4 | 5 | 97 | Không có |
| WebGPU | 155 | 5 | 6 | 139 | 126 |

Cả hai cảnh báo từng bị chặn khi đổi nguồn đều được xếp hàng và gửi trong mô phỏng. Trên WASM, thông báo ở mẫu 115 cũng phải chờ vì mẫu 97 đã chiếm lượt gửi trước. Mọi cặp lượt gửi liên tiếp trong mỗi phiên cách nhau ít nhất 30 giây. Mẫu 126 vẫn hiện cảnh báo tại chỗ nhưng không gửi do cùng nguồn. Không có dữ liệu xác nhận 11 tin trên điện thoại, không có thêm nhãn để kết luận độ chính xác thay đổi.

## Kiểm tra phần mềm

- 44 kiểm thử JavaScript và 13 kiểm thử Python đạt trên máy phát triển. Hai kiểm thử phát lại yêu cầu đúng tệp phiên E13 theo SHA-256. Nếu thiếu dữ liệu cục bộ, chúng được bỏ qua.
- Chrome headless chạy local đã mở giao diện máy tính và khung 390 px. Đã khởi tạo được phiên WASM với mô hình thật mà không cần chạy suy luận thử. Chưa đo lại WebGPU hoặc độ trễ đầu cuối trên máy nhóm sau thay đổi.
- [Đối chiếu HTTPS](checks.json) kiểm tra nội dung công khai và trạng thái API khi thiếu mã vận hành. Không gửi tin Telegram trong quá trình kiểm thử E14.

## Giới hạn

Tin chờ nằm trong bộ nhớ của thẻ. Tắt gửi tự động, hủy tin, xóa lịch sử hoặc rời trang có thể làm tin chưa gửi bị hủy. Thời gian chờ tối đa là 60 giây. Các trường hợp hết hạn, lỗi mạng và nhiều thẻ gửi cạnh tranh có thể làm số tin thực tế thấp hơn mô phỏng.
