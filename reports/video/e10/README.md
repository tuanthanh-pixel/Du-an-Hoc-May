# E10 · Đánh giá cảnh báo trên 20 video

**E8 phát cảnh báo ít nhất một lần trên 11/12 clip đã có khói hoặc lửa. Hai trong năm clip nền phát sinh 7 đợt báo giả.** Kết quả ngày 25/12/2026, seed 3407, ngưỡng 0,695080, mã `93d28ea` trên nhánh `experiment/e10`. Các clip không có nhãn khung bao và không có mốc bắt đầu cháy. Tỷ lệ clip có cảnh báo chưa xác nhận phát hiện đúng đối tượng hoặc phát hiện sớm.

## Kết quả ở tần số 1 Hz

| Nhóm | Clip từng báo | Mẫu báo | Cần kiểm tra | Không có ứng viên | Đợt | Ổn định |
|---|---:|---:|---:|---:|---:|---:|
| Nền | 2/5 | 17/109 | 47 | 45 | 7 | 89,42% |
| Đã có khói hoặc lửa | 11/12 | 263/355 | 84 | 8 | 26 | 90,38% |
| Chưa rõ nhãn | 2/3 | 35/70 | 24 | 11 | 7 | 83,58% |
| Toàn bộ | 15/20 | 315/534 | 155 | 64 | 40 | 89,30% |

![Chuỗi quyết định cảnh báo theo thời gian](timeline.svg)

[Mở biểu đồ riêng](timeline.svg) và rê chuột lên từng ô để xem thời điểm, điểm cảnh báo và số hộp hiển thị. [Bảng đối chiếu](clips_review.csv) nối mã video với tên tệp và SHA-256. Cột `review_id` dùng cho ảnh rà soát ban đầu, cột `clip` dùng cho kết quả chạy.

### Các trường hợp cần xem lại

- **Nền.** video_001 (ảnh cục bộ `runs/e10/review/first1.jpg`) có mặt nước và cây ven bờ, báo 5/29 mẫu trong 2 đợt. video_002 (ảnh cục bộ `runs/e10/review/first2.jpg`) là rừng nhiều màu nhìn từ trên cao, báo 12/17 mẫu trong 5 đợt. 14/17 mẫu báo giả có hộp hiển thị và tất cả hộp này đều mang nhãn khói. Ba mẫu còn lại không có hộp đạt ngưỡng 0,25. Chưa xác định được chi tiết hình ảnh nào gây nhầm vì dữ liệu trả về không có tọa độ hộp.
- **Khói hoặc cháy đã diễn ra.** 9/12 clip báo ở mẫu đầu, 5/12 báo ở mọi mẫu. Có 31/263 mẫu cảnh báo không có hộp hiển thị. Nếu yêu cầu ít nhất một lần vừa cảnh báo vừa có hộp hiển thị, còn 10/12 clip. video_010 (ảnh cục bộ `runs/e10/review/first12.jpg`) chỉ báo 3/60 mẫu, lần đầu ở 46,01 giây tính từ đầu clip, cả ba lần đều thiếu hộp hiển thị. video_016 (ảnh cục bộ `runs/e10/review/first14.jpg`) có thân cây cháy âm ỉ, cả 10 mẫu đều chuyển kiểm tra, điểm cao nhất 0,1702.
- **Ổn định.** Có 55 lần đổi giữa báo và không báo trên 514 cặp mẫu trong cùng clip. 459/514 cặp giữ nguyên trạng thái. Ví dụ video_016 đạt 100% ổn định dù chưa từng báo. Các clip chưa rõ nhãn chỉ dùng để mô tả hành vi và hiệu năng.
- **Hàm ý cho demo.** Hai clip nền có chuỗi báo dài nhất lần lượt 4 và 7 mẫu liên tiếp. Nếu chỉ yêu cầu 2 mẫu liên tiếp thì cả hai clip vẫn báo, trong khi video_010 sẽ mất cả 3 lần báo đơn lẻ. Giữ cấu hình E8, ưu tiên xem lại các vùng dự đoán nhầm khói và hiển thị rõ cảnh báo thiếu hộp. Kiểm chứng mọi thay đổi trên video mới.

## Hiệu năng trên RTX 3050 Laptop

PyTorch 2.6.0+cu124, OpenCV 5.1.0, Ultralytics 8.4.239 theo gói kết quả. Làm nóng 3 lượt. GPU dùng CUDA, xử lý mỗi lần một khung. Thời gian dưới đây không bao gồm giao diện hay phát video.

| Phép đo | Kết quả |
|---|---:|
| Suy luận trung bình / trung vị / P95 | 83,63 / 87,22 / 95,83 ms |
| Thông lượng mô hình, có tiền xử lý và E7b | 11,96 mẫu/giây |
| Thông lượng gồm đọc video và xử lý | 2,12 mẫu/giây |
| Thời gian chạy / thời lượng nguồn | 252,37 / 524,69 giây |
| CPU tiến trình, quy ước một lõi bằng 100% | 36,04% |
| RAM tiến trình cao nhất trong các lần lấy mẫu | 1.450,98 MiB |
| VRAM PyTorch cấp phát / dự trữ cao nhất | 58,32 / 80,00 MiB |

Đọc, giải mã và thu nhỏ khung dùng 205,99 giây (81,62% tổng thời gian), suy luận dùng 44,66 giây. Cả quy trình xử lý nhanh hơn thời lượng nguồn khi lấy mẫu 1 Hz. Có 16/534 mẫu mất hơn 1 giây cho đọc và suy luận, trong đó 15 mẫu thuộc video_019. Chưa thể bảo đảm thời gian thực cho mọi clip hoặc suy diễn khả năng xử lý đủ 24–60 FPS. VRAM chỉ đo phần PyTorch thống kê.

## Đối chiếu và lưu trữ

Đã kiểm tra CRC và đối chiếu SHA-256 của checkpoint, hai cấu hình, 20 clip với danh sách đầu vào. Đã kiểm tra thời điểm lấy mẫu và quyết định từ điểm số, tính lại số đợt, chuyển trạng thái, phân vị thời gian và thông lượng. CPU, VRAM và tổng thời gian lấy từ lần chạy trên máy nhóm. [Báo cáo máy nhóm](evaluation20/README.md), [metrics.json](evaluation20/metrics.json), [clips.csv](evaluation20/clips.csv), [frames.csv](evaluation20/frames.csv). Giữ ZIP gốc tại `runs/e10/E10_results.zip`.

## Dữ liệu trước khi suy luận

| Nhóm | Clip | Thời lượng (giây) | Mẫu dự kiến ở 1 Hz |
|---|---:|---:|---:|
| Nền | 5 | 106,39 | 109 |
| Khói hoặc cháy đã diễn ra | 12 | 349,61 | 355 |
| Chưa rõ nhãn | 3 | 68,70 | 70 |
| Quan sát được thời điểm bắt đầu | 0 | 0 | 0 |
| Tổng | 20 | 524,69 | 534 |

Mỗi clip lấy mẫu từ giây 0. Đã kiểm tra metadata, thời gian gói hình, trùng tệp theo SHA-256, CRC của ZIP và cấu hình E8.

## Bằng chứng và quyết định gán nhãn

Rà soát thủ công các khung hình lấy mẫu từ từng video, xem kỹ khung đầu của các ca khó. Kết hợp với cách xếp thư mục ban đầu của nhóm. Các nhãn phục vụ phân tích thăm dò, chưa xác minh từng khung hoặc nguồn sự kiện độc lập.

- Giữ 5 clip nền (ảnh cục bộ `runs/e10/review/group1.jpg`) gồm cảnh mặt nước, rừng, đường và thác nước. Không thấy khói hoặc lửa trong các khung đã xem. Giữ 5 clip đang cháy (ảnh cục bộ `runs/e10/review/group6.jpg`) có dấu hiệu rõ từ đầu.
- Trong 5 clip dự kiến đo khởi phát (ảnh cục bộ `runs/e10/review/group11.jpg`), khói đã xuất hiện trên gốc cây (13455642), giữa cây cháy dở (14035495) và đống củi (4852162). Hai góc quay 8552756 và 8552835 cho thấy thân cây đã cháy âm ỉ sát tảng đá. Ngọn lửa rõ hơn về sau không đủ để xác định lúc khói hoặc lửa xuất hiện lần đầu. Xếp cả 5 vào `ongoing`.
- Trong nhóm ban đầu chưa rõ nhãn (ảnh cục bộ `runs/e10/review/group16.jpg`), 11936435 và 14035666 đã có khói trên nền cháy từ đầu. Xếp hai clip này vào `ongoing`. Giữ 13382973 và 13382985 ở `unlabeled` vì hơi nước từ vòi chữa cháy khó tách khỏi khói. Cảnh rừng có dấu cháy cũ 17512766 cũng để ở nhóm này do chưa xác nhận được toàn cảnh.
- Nhiều góc quay có thể thuộc cùng sự kiện. Không coi 20 video là 20 vụ cháy độc lập. Một số cảnh ghi lại lửa trại hay giai đoạn sau cháy. Không suy rộng thành hiệu quả phát hiện cháy rừng từ xa.

## Giới hạn khi viết báo cáo

Độ trễ từ khi khởi phát và recall sự kiện phải ghi **N/A**. Thời gian tới cảnh báo đầu trong clip chỉ tính từ lúc video bắt đầu. Có 7 đợt báo giả trên 106,39 giây nền, quy đổi thành 236,87 đợt/giờ. Chỉ một đợt thay đổi đã làm con số dao động 33,84 đợt/giờ. Thời lượng nền ngắn và các đợt tập trung ở hai cảnh nên không dùng tỷ lệ này để dự báo một giờ vận hành thực tế. Tỷ lệ mẫu nền có cảnh báo 15,60% cũng không so trực tiếp được với FPR 2,17% trên ảnh test D-Fire vì dữ liệu và đơn vị quan sát khác nhau.

## Chạy trên máy nhóm

Gửi riêng `runs/e10/E10_inputs_20clips.zip`. Đặt tệp cạnh `data.yaml` trên máy nhóm và dùng thư mục giải nén mới, tránh trộn với gói cũ. Bản gốc trên máy chuẩn bị vẫn nằm trong `runs/e10/inputs`. Bản đã rà soát nằm trong `runs/e10/ready20`.

```powershell
git fetch origin
git switch experiment/e10
git pull --ff-only origin experiment/e10
python -m zipfile -e E10_inputs_20clips.zip runs/e10/ready20
python -m src.run_e10 --check --inputs runs/e10/ready20
python -m src.run_e10 --inputs runs/e10/ready20 --out runs/e10/evaluation20
```

Kỳ vọng 20 clip và 534 mẫu. Trả về `runs/e10/evaluation20/E10_results.zip`. Xem thêm [định nghĩa chỉ số](../../../docs/evaluation/video.md).
