# E16 · Bàn giao Canh Rừng

Phiên bản này giữ nguyên YOLO11n + Beta EDL, quyết định ảnh E8 và rủi ro hộp E7b. [Sơ đồ mô hình và hệ thống](model/architecture.md) mô tả hai cách chạy. [Bảng E15](../reports/e15/README.md) lưu kết quả đã chốt.

## Nhận gói riêng của nhóm

Lấy `CanhRung-E16.zip` và `CanhRung-E16.zip.sha256` từ người bàn giao. GitHub chứa mã và số liệu tổng hợp. ZIP bổ sung dữ liệu cục bộ, không dùng để phát hành công khai. Kiểm tra mã băm với nguồn tin cậy trước khi chạy mã hoặc mở checkpoint.

Trong PowerShell, đặt hai tệp cạnh nhau rồi giải nén vào thư mục mới.

```powershell
$zip = "CanhRung-E16.zip"
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw) -split '\s+')[0]
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw "ZIP không khớp" }
if (Test-Path -LiteralPath CanhRung-E16) { throw "Chọn thư mục mới" }
Expand-Archive -LiteralPath $zip -DestinationPath CanhRung-E16
Set-Location -LiteralPath CanhRung-E16
python -m src.deployment.handoff --verify
```

Lệnh cuối chỉ cần Python 3.10, đọc `E16-manifest.json` và kiểm tra từng tệp trước khi tạo lại báo cáo. Sau đó cài [môi trường CPU](setup.md#demo-python-và-kiểm-thử). Dùng các lệnh sau từ thư mục chứa `data.yaml`.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.deployment.local_server --check
& $python -m src.deployment.build_site --build-only
& $python -m src.deployment.local_server
```

Mở [localhost:8765](http://127.0.0.1:8765) cho bản PyTorch. Bản dựng ONNX nằm tại `runs/e11d/site/`. Xem [cách chạy trong trình duyệt](deployment/onnx.md). Các lệnh trên không triển khai Cloudflare và không gửi Telegram.

| Thành phần | Công dụng |
|---|---|
| `runs/proposed/yolo11n_edl_beta/weights/best.pt` | Checkpoint Beta đã khóa, dùng cùng `reports/e8/demo.json` và `reports/e7b/demo.json` |
| `runs/e11c/E11c_inputs.zip` và `E11c_results.zip` | ONNX, cấu hình, 128 ảnh validation RGB và kết quả đối chiếu. Giữ nguyên hai ZIP |
| `runs/e16/samples/` | 4 ảnh mẫu của giao diện local và 3 video có thể chọn từ máy. Không dùng làm tập đánh giá |
| `reports/` | Bảng, biểu đồ và số liệu để đối chiếu mà không chạy lại mô hình |

Ba clip minh họa được chọn theo [kết quả E10](../reports/video/e10/clips_review.csv) và [quyết định từng mẫu](../reports/video/e11a/with_risks/clips.csv). Với E8 ở 1 Hz, `video_017` đã có khói/lửa và báo 11/12 mẫu, `video_016` đã có khói/lửa nhưng bỏ sót cả 10 mẫu, `video_002` là nền và báo giả 12/17 mẫu. Các số này đếm mẫu, không đếm tin Telegram.

Gói không gồm D-Fire đầy đủ, bộ 20 video, môi trường ảo, thư viện npm, lịch sử Git hoặc thông tin đăng nhập. Muốn [huấn luyện](model/training.md) hay [đo lại toàn bộ video](evaluation/video.md), lấy dữ liệu riêng từ nhóm. Dùng bản Git để triển khai. Chỉ chuyển thư mục site đã dựng lên Pages.

## Đọc kết quả

| Câu hỏi | Kết quả và giới hạn |
|---|---|
| Phát hiện đối tượng có tốt hơn? | Trên validation, mAP@50–95 của Beta đạt 40,41% so với YOLO11n 40,19%. Chênh lệch +0,22 điểm phần trăm ở seed 3407 cần được kiểm tra thêm qua nhiều seed. [Bảng detector](../reports/e15/detectors.csv) |
| Bất định còn lặp lại confidence? | Tương quan Pearson với `1 − confidence` giảm từ 0,99998 ở Dirichlet xuống 0,5070 ở Beta. Riêng Beta u đạt AUROC 0,5421 trong các khoảng confidence E1. Tín hiệu bớt trùng nhưng khả năng nhận biết hộp sai vẫn yếu. [Phân tích E1](model/uncertainty.md) |
| Thêm u vào E7b có ích đến đâu? | Trên 6.407 cặp hộp có confidence ≥ 0,25, Conditional AUROC đạt 0,5174 với `1 − confidence`, 0,6302 với ngữ cảnh và 0,6387 khi thêm u. Chênh lệch ghép cặp +0,0084 có khoảng tin cậy 95% từ −0,0070 đến +0,0241. Chưa xác nhận được lợi ích riêng ổn định của u. [Bảng rủi ro](../reports/e15/boxes.csv) |
| Cảnh báo ảnh đánh đổi điều gì? | Trên 1.963 ảnh test đã lọc pHash, E8 đạt recall 95,91% và FPR 2,17% so với baseline 96,93% và 5,07%. E8 giảm 20 ảnh nền báo giả, bỏ sót thêm 13 ảnh dương. Recall có hộp hiển thị đạt 91,35%. [Bảng cảnh báo](../reports/e15/alerts.csv) |
| EDL có giải thích mức giảm báo giả? | Cùng mạng Beta, phương án bỏ u khỏi bộ phân loại cảnh báo đạt recall 95,99% và FPR 1,74% (12/691), so với 15/691 của E8. Đối chứng này chỉ bỏ u ở bước quyết định. Chưa tách được tác động của huấn luyện nhánh Beta. Giữ nguyên lựa chọn đã khóa trước test. |
| Có thể kết luận phát hiện sớm? | E8 từng báo trên 11/12 clip đã có khói hoặc lửa và 2/5 clip nền. Ba clip chưa rõ nhãn. Chỉ có 106,39 giây nền và thiếu mốc khởi phát. Chưa ước lượng được độ trễ phát hiện hay số đợt giả mỗi giờ đáng tin cậy. [Giới hạn](limitations.md) |

Website chạy mô hình khi thẻ còn mở và có nguồn hình. Người vận hành cần xác minh cảnh báo. [Telegram](deployment/telegram.md) mặc định mô phỏng.

## Tạo lại gói

Trên máy lưu bản Git đã commit, đặt trọng số, hai ZIP E11c và video gốc tại `runs/e10/ready20/videos/` theo [danh sách E10](../reports/video/e10/clips_review.csv). Di chuyển gói cũ sang nơi lưu trữ nếu đã tồn tại. Chạy `python -m src.deployment.handoff`. Hai tệp đầu ra nằm ở `runs/e16/`. Mỗi lần đóng gói gắn với một commit và có mã SHA-256 riêng.
