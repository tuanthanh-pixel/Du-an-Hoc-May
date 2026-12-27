# Đánh giá cảnh báo trên video

[Đo trên video gốc](../../reports/video/e10/README.md) · [So sánh quy tắc thời gian](../../reports/video/e11a/README.md) · [Cảnh báo hai cấp](../../reports/video/e11b/README.md)

Ứng dụng ghi sự kiện ngay khi mẫu đầu tiên báo. Mức lặp lại yêu cầu mẫu hiện tại và ít nhất một trong hai mẫu trước cùng báo. Ba mẫu yên lặng liên tiếp, thao tác tua, đổi nguồn hoặc khoảng cách mẫu vượt hai giây sẽ đóng đợt. [Cách gửi thông báo](../deployment/telegram.md) còn phụ thuộc khoảng chờ. Khi báo cáo cần phân biệt mẫu, đợt và thông báo.

## Đo từng mẫu và đợt báo trong E10

Giữ nguyên YOLO11n Beta EDL, E8 và E7b. Đo trên video mới, không huấn luyện lại hoặc thay ngưỡng. Chỉ số này bổ sung cho đánh giá theo ảnh trên D-Fire.

### Chạy trên máy GPU

Dùng máy nhóm có PyTorch CUDA, Ultralytics 8.4.239, OpenCV có FFmpeg, NumPy, PyYAML, pandas, SciPy, scikit-learn và psutil. Mặc định E10 đọc `runs/e10/ready20/`. Trên máy mới, nhận riêng `E10_inputs_20clips.zip`, đặt gói trong `runs/e10/` và chạy lệnh giải nén sau từ thư mục gốc. Bỏ qua lệnh này nếu đã có `ready20/`.

```powershell
python -m zipfile -e runs/e10/E10_inputs_20clips.zip runs/e10/ready20
```

Kiểm tra đầu vào trước khi chạy trên GPU. Bộ đã duyệt gồm 20 clip và 534 mẫu, với 5 clip nền, 12 clip đã có khói hoặc lửa và 3 clip chưa rõ nhãn.

```powershell
python -m src.video.benchmark --check
python -m src.video.benchmark
```

`--check` kiểm tra ba tệp mô hình, môi trường, thông tin video, nhãn và tệp trùng. Bước này chưa chạy suy luận. Máy không có CUDA có thể kiểm tra bằng `python -m src.video.benchmark --check --device cpu`. Không trộn kết quả đo trên các thiết bị khác nhau.

**Gửi lại duy nhất `runs/e10/evaluation/E10_results.zip`.** Gói gồm README, metrics.json, clips.csv và frames.csv. Không kèm khung hình, video, tên tệp gốc hay checkpoint. Mỗi clip có mã và SHA-256 để đối chiếu. Muốn chạy lại sau khi bổ sung dữ liệu, dùng thư mục mới như `--out runs/e10/evaluation_02`. Giữ các gói đầu vào, kết quả và video ngoài Git.

### Đánh giá một bộ video mới

Giữ nguyên bộ 20 clip. Tạo thư mục riêng, ví dụ `runs/e10/new_clips/`, với bản sao của `best.pt`, `e8.json`, `e7b.json` từ bộ đã duyệt. Thêm `onsets.csv` và thư mục `videos/` theo mô tả dưới đây. Dùng `--inputs` khi kiểm tra và khi đánh giá.

```powershell
python -m src.video.benchmark --check --inputs runs/e10/new_clips --device cpu
python -m src.video.benchmark --inputs runs/e10/new_clips --out runs/e10/evaluation_new
```

Đặt MP4 hoặc WebM có tốc độ khung hình cố định trực tiếp trong các thư mục sau. Dùng clip có quyền sử dụng, giữ lại nguồn và mốc cắt trong ghi chú cục bộ. Tránh video tổng hợp, tua nhanh, cảnh chuyển đột ngột, nhiều bản của cùng một sự kiện hoặc khung đã vẽ dự đoán. Xác định nhãn trước khi xem dự đoán.

| Thư mục trong `runs/e10/new_clips/videos/` | Điều kiện | Chỉ số bổ sung |
|---|---|---|
| `background/` | Suốt clip không có khói hay lửa. Có thể có mây, bụi, sương hoặc nắng đỏ | Đợt báo giả mỗi giờ |
| `onset/` | Một sự kiện, có đoạn nền trước đó, thấy rõ khói hoặc lửa bắt đầu và còn xuất hiện đến cuối | Độ trễ và recall sự kiện |
| `ongoing/` | Đã có khói hoặc lửa ở khung đầu | Thời điểm báo đầu trong clip |
| `unlabeled/` | Chưa chắc nhãn hoặc chưa xác định được mốc khởi phát | Tốc độ, trạng thái và độ ổn định |

Với từng tệp trong `onset/`, ghi tên tệp và thời điểm đầu tiên mắt người thấy khói hoặc lửa, tính bằng giây từ đầu clip, dấu chấm thập phân. Ví dụ nội dung `runs/e10/new_clips/onsets.csv` khi đã thêm hai clip tương ứng.

```csv
file,onset_s
forest_a.mp4,12.4
forest_b.mp4,8
```

Nếu chưa có clip khởi phát, chỉ giữ dòng tiêu đề. Có thể tìm bằng từ khóa `wildfire smoke first visible fixed camera` hoặc `forest fog static camera`. Ưu tiên nhiều cảnh độc lập và thời lượng nền dài. Ví dụ 1 đợt trong 2 phút quy đổi thành 30 đợt/giờ, ước lượng rất nhạy với từng đợt. Báo cáo cả số đợt và tổng giờ quan sát.

### Đọc kết quả

- Lấy một mẫu mỗi giây ở khung gần nhất, thu cạnh dài về tối đa 1.280 px rồi dùng cùng xử lý E8 với đầu vào 640 px. Giữ ngưỡng cảnh báo từ cấu hình đã khóa. E7b cung cấp rủi ro hộp. Không lọc cảnh báo theo thời gian.
- Một đợt bắt đầu khi chuyển từ trạng thái chưa báo sang `alert`, kể cả mẫu đầu. `review` và `no_candidate` kết thúc đợt. Chỉ tính báo giả trên clip nền đã xác minh. Tính tổng số đợt chia tổng số giờ nền.
- Độ trễ tính từ mốc gán nhãn đến đầu đợt cảnh báo mới đầu tiên từ mốc đó trở đi. Đợt có sẵn trước mốc không được tính. Recall sự kiện dùng tất cả clip khởi phát, kể cả clip thiếu mẫu sau mốc. Trung vị trễ chỉ tính trên ca phát hiện. Không cộng thời gian xử lý vào trục thời gian video. Độ phân giải lấy mẫu xấp xỉ một giây.
- Độ ổn định là tỷ lệ cặp mẫu liên tiếp cùng trạng thái báo hoặc cùng trạng thái chưa báo, không nối hai clip. Đọc cùng tỷ lệ mẫu cảnh báo, số lần đổi trạng thái và chuỗi báo dài nhất. Hệ thống luôn im lặng cũng đạt độ ổn định 1.
- Làm nóng ba lượt trước khi đo. Đo từ tiền xử lý đến quyết định và rủi ro từng hộp, đồng bộ CUDA. FPS mô hình bằng số mẫu chia tổng thời gian suy luận. Thông lượng toàn quy trình gồm đọc video và xử lý, bỏ qua trình duyệt, ghi báo cáo và thời gian chờ phát. Không suy diễn khả năng xử lý mọi khung hình 4K từ phép đo 1 Hz.
- CPU tính theo thời gian tiến trình trên thời gian thực, một lõi tương ứng 100%. RAM là RSS cao nhất tại các lần lấy mẫu. VRAM là đỉnh PyTorch cấp phát và dự trữ, tách riêng. Chỉ số thiếu dữ liệu ghi N/A hoặc null.
- Báo cáo đo hành vi cảnh báo toàn ảnh. Không có nhãn hộp nên chưa xác nhận đúng vị trí, lớp hoặc tái tính mAP. Không dùng các clip này để điều chỉnh E8.

## So sánh các quy tắc trong E11a

Mục tiêu là giảm số đợt báo giả và số lần đổi trạng thái mà vẫn giữ cảnh báo sớm. Đánh giá thăm dò trên dữ liệu E10, không huấn luyện, không thay chính sách demo. Không dùng tập test D-Fire để điều chỉnh ngưỡng.

### Chạy lại từ kết quả E10

Đặt `E10_results.zip` trong `runs/e10/`. Chạy từ thư mục gốc với Python và NumPy. Chọn thư mục đầu ra mới cho từng lần.

```powershell
python -m src.video.compare_policies --source runs/e10/E10_results.zip --out runs/e11a/replay
python -m unittest discover -s tests/video -p test_compare_policies.py -v
```

Chương trình đối chiếu mốc lấy mẫu, điểm số, quyết định và thống kê với báo cáo kèm theo ZIP. Kết quả gồm `metrics.json`, `clips.csv` và `frames.csv`. Gói E10 gốc chỉ có số hộp hiển thị. Khi thiếu cột `box_risks`, chương trình bỏ qua hai quy tắc cần điểm E7b và ghi rõ trạng thái này.

### Bổ sung điểm rủi ro trên máy nhóm

Giữ nguyên môi trường CUDA E10, Ultralytics 8.4.239 và thư mục `runs/e10/ready20` đã giải nén. Nếu thiếu, giải nén lại gói `E10_inputs_20clips.zip` vào đó trước. Chạy từ thư mục gốc.

```powershell
python -m src.video.benchmark --check --inputs runs/e10/ready20
python -m src.video.benchmark --inputs runs/e10/ready20 --out runs/e11a/risks --box-risks
```

Kiểm tra có đủ 20 clip, 534 mẫu trước khi chạy suy luận. Gửi lại **`runs/e11a/risks/E11a_results.zip`**. Gói có các bảng E10 cùng danh sách điểm rủi ro E7b cho từng hộp hiển thị, không kèm video hoặc trọng số. Báo cáo trong ZIP mô tả E8. Để so sánh các chính sách trên cùng lượt suy luận mới, đặt ZIP tại `runs/e11a/` rồi chạy lệnh bên dưới.

```powershell
python -m src.video.compare_policies --source runs/e11a/E11a_results.zip --out runs/e11a/with_risks
```

Đối chiếu SHA-256 clip, checkpoint, cấu hình, số mẫu và quyết định với E10 trước khi so sánh hai lần chạy. Dùng chính sách E8 cùng lượt làm mốc nếu điểm thay đổi.

### Quy tắc thử nghiệm

Mỗi clip khởi tạo lại bộ nhớ. Tần số 1 Hz. Chỉ dùng mẫu hiện tại và quá khứ. Không có ứng viên thì không phát cảnh báo, đặt lại EMA và trạng thái bật. Mẫu này vẫn được tính là một phiếu âm trong cửa sổ. Có ứng viên nhưng không báo thì chuyển kiểm tra.

| Mã | Quy tắc |
|---|---|
| e8 | Dùng quyết định gốc, ngưỡng điểm ảnh 0,6950797158 |
| ema | Mẫu đầu dùng điểm hiện tại. Sau đó lấy 50% điểm hiện tại và 50% điểm đã làm mượt trước đó, giữ ngưỡng E8 |
| vote_2of3 | Cần ít nhất 2 lần E8 báo trong tối đa 3 mẫu gần nhất, bao gồm hiện tại |
| hysteresis | Bật theo ngưỡng E8, tắt khi điểm giảm dưới ngưỡng E8 trừ 0,10 |
| two_in_row | E8 phải báo ở cả mẫu hiện tại và mẫu trước |
| visible | Cần E8 báo và có ít nhất một hộp đạt confidence 0,25 |
| vote_visible | Bỏ phiếu 2/3 trên tín hiệu visible |
| risk | Như visible, đồng thời có ít nhất một hộp hiển thị với fp_risk ≤ 0,50 |
| vote_risk | Bỏ phiếu 2/3 trên tín hiệu risk |

Các tham số là lựa chọn thăm dò cố định. So sánh risk với visible, vote_risk với vote_visible để tách ảnh hưởng của yêu cầu phải có hộp. Các quy tắc biểu quyết có thể duy trì cảnh báo bằng hai phiếu trước ngay cả khi mẫu hiện tại chỉ có ứng viên yếu.

### Cách đọc

- Xem đồng thời số đợt báo giả, số mẫu nền bị báo và số clip nền bị báo. Gộp nhiều đợt ngắn có thể làm tổng thời gian báo tăng.
- Với nhóm đã cháy, báo cáo số clip từng báo, số mẫu báo, clip mất cảnh báo, thời điểm báo đầu và độ lệch so với E8 trên các clip cả hai cùng báo. Mẫu không có báo đầu không được gán độ trễ bằng 0.
- Độ ổn định là tỷ lệ cặp mẫu liên tiếp trong cùng clip giữ trạng thái báo hoặc không báo. Chỉ số này không đo tính đúng sai. Ba clip chưa rõ nhãn chỉ tham gia thống kê hành vi.
- Tập 20 clip hiện tại không có mốc khởi phát. Recall sự kiện và độ trễ phát hiện phải để N/A. Cần clip độc lập để xác nhận trước khi đổi quyết định cảnh báo.
