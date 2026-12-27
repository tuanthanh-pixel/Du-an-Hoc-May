# Cảnh báo Telegram và thời gian chờ

Trang [Canh Rừng](https://canh-rung.pages.dev/) mặc định mô phỏng. Chỉ bật gửi thật cho video hoặc webcam được phép chia sẻ. Mô hình vẫn chạy trong trình duyệt. Đóng thẻ sẽ dừng giám sát. Cần xác minh cảnh báo bằng quan sát thực tế.

## Thiết lập một nơi nhận cố định

1. Dùng bot riêng của nhóm. Nếu token từng xuất hiện trong chat hoặc ảnh chụp, vào [BotFather](https://t.me/BotFather), dùng `/revoke` để thu hồi, sau đó lấy token mới bằng `/token` nếu cần. Kiểm tra bot không gắn webhook của dịch vụ khác.
2. Mở PowerShell riêng trong thư mục gốc trên máy triển khai, nơi có gói E11c, thư viện E11d và hồ sơ Wrangler `canh-rung`. Chạy `python -m src.deployment.setup_telegram`. Nhập token mới vào lời nhắc ẩn. Không đưa token vào lệnh, website hay chat.
3. Nhắn dòng lệnh ngẫu nhiên mà chương trình hiển thị cho bot hoặc thêm bot vào nhóm và gửi dòng đó trong nhóm. Bot cần quyền gửi tin và quyền gửi ảnh nếu sử dụng ảnh. Nhấn Enter trong PowerShell. Kiểm tra đúng bot, tên và ID nơi nhận trước khi gõ `OK`.
4. Chương trình lưu bốn secret cho môi trường production qua đầu vào chuẩn của Wrangler, tạo mã vận hành bắt đầu bằng `cr_` và triển khai lại trang. Cất mã vào trình quản lý mật khẩu, đóng cửa sổ sau khi hoàn tất. Chạy lại sẽ thay mã cũ khi bản mới được phát hành. Không chia sẻ ảnh màn hình terminal.
5. Tải lại trang, bấm **Telegram · Mô phỏng**, nhập mã vận hành và chọn **Kiểm tra kết nối**. Kiểm tra tên nơi nhận. Chọn **Gửi tin thử**, xác nhận và kiểm tra tin trên điện thoại. Nút **Thử cảnh báo** ở ngoài hộp thoại luôn mô phỏng.

## Vận hành

- Bật **Tự động gửi cảnh báo** cho thẻ hiện tại. Tùy chọn gửi ảnh độc lập với lưu ảnh trên thiết bị. Quyền này áp dụng khi đổi nguồn. Ngắt kết nối hoặc tải lại trước khi mở dữ liệu riêng tư.
- Chỉ đợt cảnh báo lặp lại đủ điều kiện theo [quy tắc video](../evaluation/video.md) mới tự gửi. Tin chứa loại nguồn, thời gian máy chủ theo giờ Việt Nam, điểm cảnh báo và tối đa bốn hộp. Ảnh JPEG có chú thích chỉ được gửi khi bật riêng. Không gửi toàn bộ video, tên tệp hoặc lịch sử.
- D1 lưu mã sự kiện và thời điểm thử gửi. Các lượt gửi thành công qua bước chống trùng sẽ dọn mục cũ hơn 24 giờ. Một lượt thử chiếm 30 giây cho cả nhóm, kể cả tin thử và lần lỗi. Không tự gửi lại khi chưa xác nhận được kết quả. Kiểm tra Telegram trực tiếp. Xóa lịch sử trình duyệt không thu hồi tin.
- Mã vận hành là quyền gửi dùng chung, chỉ cấp cho người tin cậy. Máy chủ không kiểm chứng được cảnh báo từ mô hình trên máy khách. Khi nghi ngờ lộ mã, thiết lập lại. Nếu lộ token, thu hồi ngay tại BotFather.

## Khi hai nguồn báo gần nhau

- Mở video hoặc phiên webcam mới đặt lại phiếu và khoảng chờ tại chỗ. Tua trong cùng nguồn chỉ đặt lại phiếu và đợt cảnh báo. Mẫu hiện tại và ít nhất một trong hai mẫu liền trước phải báo mới đủ điều kiện gửi.
- D1 giữ giới hạn dùng chung 30 giây và ngăn gửi trùng mã sự kiện. Trong lúc chờ, thẻ giữ nội dung cảnh báo, hiển thị đếm ngược và cho phép **Hủy tin chờ**. Dừng hoặc đổi nguồn vẫn giữ tin đang chờ. Tắt gửi tự động, ngắt kết nối, xóa lịch sử hoặc rời trang sẽ hủy tin chưa gửi. Tắt gửi ảnh thu hồi quyền đính kèm ảnh của các tin chờ.
- Tin không được lưu vào hàng đợi trên máy chủ. Giữ thẻ mở, ưu tiên ở phía trước. Tin quá 60 giây không bắt đầu gửi nữa. Không thể thu hồi một yêu cầu đã chuyển đi bằng cách tắt gửi tự động. Tin thử thao tác trực tiếp và không tự gửi lại.
- Nếu một thẻ khác vừa gửi, máy chủ có thể trả mã 429 kèm số giây cần chờ. Trình duyệt chỉ thử lại một lần với cùng mã sự kiện khi có xác nhận này. Không thử lại với mã đã dùng, lỗi mạng hay kết quả chưa rõ. Tin bị trì hoãn ghi rõ thời gian trong tin là giờ gửi.

## Triển khai và kiểm thử

`functions/api/telegram.js` chỉ hoạt động trên tên miền chính, với D1 `ALERTS` đã tạo bảng bằng `src/web/schema.sql`. Không đưa thư mục functions vào thư mục tĩnh. Giữ các secret `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_LABEL` và `OPERATOR_KEY` trên Cloudflare. Khi đã tải secret thành công nhưng phát hành lỗi, chạy lại lệnh deploy cuối từ thư mục gốc.

```powershell
node --test tests/web/test_temporal.js tests/web/test_detector.mjs tests/web/test_alert_events.js tests/web/test_telegram_api.mjs
python -m unittest discover -s tests/deployment -p test_build_site.py -v
python -m unittest discover -s tests/deployment -p test_setup_telegram.py -v
python -m src.deployment.build_site --build-only
wrangler.cmd pages deploy runs/e11d/site --project-name canh-rung --branch main --profile canh-rung
```

Các kiểm thử dùng Node 24, SQLite trong bộ nhớ, Telegram giả lập và thư viện đã cài theo [hướng dẫn ONNX](onnx.md). Tham khảo [Telegram Bot API](https://core.telegram.org/bots/api), [Pages bindings](https://developers.cloudflare.com/pages/functions/bindings/) và [hạn mức D1](https://developers.cloudflare.com/d1/platform/pricing/).
