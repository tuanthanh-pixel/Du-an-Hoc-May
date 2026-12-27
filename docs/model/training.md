# Huấn luyện YOLO11n và Beta EDL

Dùng máy nhóm có GPU cho huấn luyện. Nếu chỉ cần xem kết quả hoặc chạy demo, xem [đánh giá ảnh](../evaluation/detection.md) và [chạy local](../deployment/local.md).

## Dữ liệu và môi trường

1. Dùng Python với PyTorch hỗ trợ CUDA, torchvision, Ultralytics 8.4.239, OpenCV, Pillow, PyYAML, NumPy, pandas, SciPy và scikit-learn. Đối chiếu phiên bản với [metadata Beta](../../reports/model/edl/edl_experiment_metadata_yolo11n_edl_beta.json).
2. Chuẩn bị `yolo11n.pt` và D-Fire. Trên máy mới, xem `python -m src.data_tools.prepare_dfire --help` rồi chạy `python -m src.data_tools.prepare_dfire --source "D:\D-Fire"` với đường dẫn thật. Giữ cấu trúc `data/{train,val,test}/{images,labels}/` theo [data.yaml](../../data.yaml).
3. Kiểm tra [sửa nhãn](../../reports/eda/label_repairs.json), [danh sách validation](../../reports/eda/validation_split.json) và [rò rỉ giữa các tập](../../reports/eda/split_leakage_audit.json). Giữ các ảnh gần trùng trong cùng nhóm pHash. Không chia lại dữ liệu khi tái lập kết quả.

## Cấu hình đã dùng

| Thuộc tính | [YOLO11n gốc](../../configs/baseline_train.yaml) | [YOLO11n + Beta](../../configs/edl_beta_train.yaml) |
|---|---|---|
| Seed, kích thước | 3407, 640 px | 3407, 640 px |
| Epoch tối đa, patience | 100, 10 | 100, 10 |
| Batch cấu hình | Tự chọn | Tự chọn |
| Epoch tốt nhất theo mAP@50–95 validation | 76 | 76 |
| Thư mục đầu ra mặc định | `runs/baseline/yolo11n/` | `runs/proposed/yolo11n_edl_beta/` |

Nhánh Beta dùng trọng số KL, bằng chứng và nền bằng 1, tăng dần hệ số KL trong 10 epoch. Lần chạy đã báo cáo dùng batch 10, dừng ở epoch 86. Batch thực tế có thể thay đổi theo GPU. Xem [nhật ký Beta](../../reports/model/edl/results_yolo11n_edl_beta.csv) và [baseline](../../reports/model/baseline/results.csv).

## Chạy trên máy nhóm

```powershell
python -m src.training.run_edl --mini
python -m src.training.run_edl --device 0
python -m src.training.run_edl --status
```

Lệnh đầu kiểm tra một epoch với 1% dữ liệu train trong thư mục riêng. Lệnh thứ hai chạy Beta hoặc tiếp tục từ checkpoint khả dụng. Lệnh cuối đọc tiến độ từ `runs/training_state_edl_beta.json` và cập nhật `BAO_CAO_TIEN_DO_EDL_BETA.md`. Dùng Ctrl+C để tạm dừng, sau đó gọi lại lệnh thứ hai. Tránh ghi đè lượt đã chốt.

Có thể chạy trực tiếp `python -m src.training.train_edl --device 0` khi cần một lượt mới độc lập với trình quản lý tiến độ. Muốn huấn luyện đối chứng, dùng `python -m src.training.train_baseline` hoặc trình tiếp tục `python -m src.training.run_baseline`.

## Bàn giao và kiểm chứng

Giữ `weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml` và `edl_experiment_metadata.json` của lượt Beta. Chuyển checkpoint qua kênh riêng của nhóm. Ghi rõ seed, split, phiên bản thư viện, thiết bị và tham số ghi đè.

Bản demo kiểm tra SHA-256 của checkpoint và cấu hình. Huấn luyện lại tạo một ứng viên mới. Cần đánh giá trên validation, hiệu chỉnh và khóa lại các hệ số phù hợp trước khi thay đổi bản phát hành. Đọc [quy trình đánh giá](../evaluation/detection.md) trước khi sử dụng bất kỳ tập test nào.
