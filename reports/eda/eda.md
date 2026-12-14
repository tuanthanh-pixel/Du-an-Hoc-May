# Báo cáo EDA dữ liệu D-Fire

Nguồn: `data`

## Tổng quan

| Tập | Ảnh | File nhãn | Ảnh thiếu nhãn | Nhãn rỗng | Ảnh lỗi | Dòng nhãn sai |
|---|---:|---:|---:|---:|---:|---:|
| test | 4306 | 4306 | 0 | 2005 | 0 | 0 |
| train | 13947 | 13947 | 0 | 6501 | 0 | 0 |
| val | 3274 | 3274 | 0 | 1332 | 0 | 0 |

## Phân bố lớp và kích thước hộp

Theo quy ước D-Fire: `0=Smoke`, `1=Fire`. Kiểm tra lại cấu hình lớp nếu dùng bản chuyển đổi từ nguồn khác.

| Tập | Số bbox Fire | Số bbox Smoke | Ảnh Fire | Ảnh Smoke | Bbox nhỏ (diện tích <1%) |
|---|---:|---:|---:|---:|---:|
| test | 2878 | 2311 | 1115 | 2081 | 2355 |
| train | 9409 | 7559 | 3779 | 6685 | 7608 |
| val | 2398 | 1984 | 928 | 1759 | 1875 |

## Chất lượng và trùng lặp

Số nhóm ảnh trùng SHA-256 chính xác: 0.
- `test`: 471 giá trị width và 449 giá trị height; phổ biến nhất width `[('1280', 1816), ('640', 1040), ('480', 164), ('540', 70), ('1024', 62)]`, height `[('720', 1804), ('360', 1132), ('352', 136), ('1080', 59), ('480', 52)]`.
- `train`: 826 giá trị width và 624 giá trị height; phổ biến nhất width `[('1280', 6424), ('640', 3059), ('480', 532), ('800', 281), ('1024', 195)]`, height `[('720', 6417), ('360', 3348), ('352', 426), ('1080', 184), ('480', 173)]`.
- `val`: 420 giá trị width và 409 giá trị height; phổ biến nhất width `[('1280', 1018), ('640', 1018), ('480', 99), ('800', 68), ('540', 65)]`, height `[('360', 1050), ('720', 1007), ('352', 138), ('480', 53), ('1080', 34)]`.

## Diễn giải

- Thống kê bbox chỉ tính các dòng nhãn hợp lệ; hiện còn 0 dòng nhãn lỗi.
- Không phát hiện ảnh trùng hoàn toàn bằng SHA-256.
- Tệp nhãn rỗng được xem là ảnh nền hợp lệ.
- Train/validation được chia theo nhóm pHash 64-bit; các ảnh nối cùng nhóm với khoảng cách Hamming ≤ 8 không bị tách qua hai tập. Chi tiết membership và seed nằm trong `validation_split.json`.
- Dataset không có video ID/source ID, nên pHash không chứng minh được độc lập nguồn tuyệt đối. So với test chính thức còn 1979 ảnh test có pHash gần train và 385 ảnh test có pHash gần validation (Hamming ≤ 8); cần tạo test sạch trước khi báo cáo đánh giá cuối.

## Việc cần làm trước huấn luyện

1. Nhãn còn thiếu: 0 ảnh train.
2. Dòng nhãn không hợp lệ: 0 train, 0 test.
3. Xác nhận cấu hình huấn luyện dùng đúng class ID: `0=Smoke`, `1=Fire`; nhãn rỗng biểu thị ảnh nền.
4. Split train/val đã chặn pHash groups với Hamming ≤ 8; cần metadata source/video ID để xác nhận độc lập nguồn tuyệt đối. Làm sạch test khỏi near-duplicates với train/val trước khi đánh giá cuối.
5. Tăng cường Mosaic, MixUp, HSV và lật ngang chỉ áp dụng cho train trong pipeline huấn luyện; không tạo bản tăng cường cho val/test.
