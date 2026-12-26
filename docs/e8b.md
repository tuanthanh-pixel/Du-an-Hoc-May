# Chạy E8b trên máy GPU

> Thử nghiệm đã dừng. Các lệnh dưới đây dùng mã ở commit `8c60360` trước khi dọn E15. Xem [kết quả](../reports/e8b/README.md) và [cấu trúc hiện tại](e15.md).

Chuẩn bị môi trường Python 3.10–3.13 có PyTorch và torchvision hỗ trợ CUDA. Có thể dùng môi trường E1. Từ thư mục gốc của repo trên máy GPU, chuyển sang nhánh E8b.

```powershell
git fetch origin
git switch experiment/e8b
```

Nếu chưa có repo, dùng `git clone --branch experiment/e8b https://github.com/tuanthanh-pixel/Du-an-Hoc-May.git` rồi vào thư mục vừa tải.

1. Dùng D-Fire đã chia như E1, gồm `data/train/{images,labels}` và `data/val/{images,labels}`. Không cần tập test.
2. Đặt `E8b_inputs.zip` từ máy ban đầu cạnh `data.yaml`. Chương trình tự lấy hai tệp trọng số và bảng pHash, giữ nguyên tệp có sẵn. Không chuyển thư mục môi trường CUDA hoặc lượt chạy dở sang máy mới.
3. Chạy các lệnh dưới đây. Chỉ chạy lệnh cuối khi bước kiểm tra nhận đúng GPU và dữ liệu.

```powershell
python -m pip install -r configs/requirements-e8b.txt
python -m src.train_ensemble --check
python -m src.train_ensemble
```

Chương trình kiểm tra các baseline đã hoàn tất trong `runs/seeds/yolo11n_seed0` và `runs/seeds/yolo11n_seed1`. Các lượt phù hợp được dùng lại. Seed còn thiếu được huấn luyện tuần tự, sau đó chạy đánh giá A–E trên validation. Giữ cửa sổ lệnh mở trong lúc chạy.

Xem tiến độ trong cửa sổ khác bằng `python -m src.train_ensemble --status`. Nếu gián đoạn, chạy lại `python -m src.train_ensemble` trên cùng máy để tiếp tục từ checkpoint gần nhất.

**Gửi lại duy nhất `runs/e8b/E8b_results.zip`.** Tệp gồm báo cáo, dự đoán, hai checkpoint tốt nhất và cấu hình huấn luyện. Để tạo lại gói khi đã có kết quả, dùng `python -m src.train_ensemble --pack`. Nếu gặp lỗi, gửi phần cuối thông báo lỗi và `runs/e8b/runner.json` nếu có. Giữ các gói ZIP ngoài Git.
