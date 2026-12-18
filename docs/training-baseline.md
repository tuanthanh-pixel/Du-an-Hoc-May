# Bước 5 — Huấn luyện baseline

## Cấu hình lần chạy đầu

Baseline là YOLO11n tiêu chuẩn, không có EDL hay nhánh uncertainty. Cấu hình ở `configs/baseline_train.yaml` dùng trọng số COCO `yolo11n.pt`, tối đa 100 epoch và Early Stopping với `patience=10` (dừng nếu validation không cải thiện trong 10 epoch liên tiếp), seed 3407 và ảnh 640 px. Batch `-1` để Ultralytics tự chọn theo bộ nhớ thiết bị. Đây là cấu hình khởi đầu để lấy mốc, chưa phải cấu hình tối ưu.

Lệnh chạy từ thư mục gốc:

```powershell
python src/train_baseline.py
```

Có thể ghi đè số epoch, kích thước ảnh, batch hoặc thiết bị bằng `--epochs`, `--imgsz`, `--batch`, `--device`. Mọi lần chạy được đặt trong thư mục mới dưới `runs/baseline/`; không bật ghi đè thư mục cũ.

## Đầu ra và báo cáo

Ultralytics lưu checkpoint tốt nhất/cuối, CSV chỉ số theo epoch, đồ thị và validation plots trong thư mục run. `src/train_baseline.py` bổ sung `experiment_metadata.json` với cấu hình hiệu lực, phiên bản thư viện, thông tin CUDA và revision Git; script huấn luyện này chỉ chạy validation, không chạy test.

## Kết quả lần huấn luyện đầu tiên

Run `runs/baseline/baseline_yolo11n_ket_qua/` huấn luyện YOLO11n tiêu chuẩn trên NVIDIA GeForce RTX 3050 Laptop GPU, dùng Ultralytics 8.4.239, PyTorch 2.6.0+cu124, Python 3.13.17, ảnh 640 px, seed 3407 và batch hiệu lực 11. Cấu hình yêu cầu tối đa 100 epoch, patience 10; Early Stopping kết thúc sau 86 epoch. Checkpoint tốt nhất là `best.pt`, ứng với epoch 76.

| Chỉ số validation tại epoch tốt nhất | Giá trị |
| --- | ---: |
| Precision | 0.75793 |
| Recall | 0.65680 |
| mAP@50 | 0.71725 |
| mAP@50:95 | 0.40189 |

Thời gian chạy tường thành ghi trong metadata là 11.457 giờ. Kết quả này là baseline ban đầu, chưa phải cấu hình tối ưu. Recall validation khoảng 65.7% cho thấy còn nhiều dư địa giảm bỏ sót; cần xem dự đoán và phân tích theo lớp/kích thước đối tượng trước khi chọn hướng cải tiến.

## Đánh giá trên tập test

Sau khi chốt checkpoint `best.pt` từ validation, đã chạy đánh giá riêng trên tập test khai báo trong `data.yaml`, với Ultralytics 8.4.239, ảnh 640 px và CPU. Tập test có 4.306 ảnh và 5.189 đối tượng được gán nhãn.

| Tập/lớp | Ảnh | Đối tượng | Precision | Recall | mAP@50 | mAP@50:95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test — tổng | 4.306 | 5.189 | 0.7787 | 0.6900 | 0.7642 | 0.4384 |
| Smoke | 2.081 | 2.311 | 0.813 | 0.759 | 0.819 | 0.501 |
| Fire | 1.115 | 2.878 | 0.744 | 0.621 | 0.709 | 0.375 |

Inference trung bình khoảng 23,4 ms/ảnh trên CPU (chưa tính toàn bộ pipeline ứng dụng); đây không phải benchmark tốc độ trên GPU triển khai. Báo cáo JSON và ảnh dự đoán/ma trận nhầm lẫn được lưu tại `runs/test_evaluation/baseline_yolo11n_test/`.

### Chạy lại đánh giá trên máy khác

Repository có script đánh giá riêng, không huấn luyện mô hình:

```powershell
python src/evaluate_test.py --weights runs/baseline/baseline_yolo11n_ket_qua/best.pt --device 0
```

Trên máy GPU khác, đặt dataset theo `data.yaml` và cung cấp checkpoint `best.pt` tại đường dẫn chỉ định (các tệp dataset/checkpoint không nhất thiết được lưu trong Git). Bỏ `--device 0` để Ultralytics tự chọn thiết bị; dùng `--device cpu` nếu cần chạy CPU. Có thể chỉnh `--batch`, `--imgsz`, `--workers`, `--data`, `--project` và `--name`. Script luôn dùng split `test`, lưu JSON/plots vào một thư mục run mới dưới `runs/test_evaluation/`, và không ghi đè kết quả cũ.

Đây là kết quả test của checkpoint baseline hiện tại. Để giữ tập test độc lập, không dùng các chỉ số này để chọn ngưỡng, chỉnh mô hình hay quyết định giữa các biến thể; các quyết định đó nên dựa trên validation. Nếu sau khi xem test tiếp tục thay đổi mô hình, cần một tập đánh giá độc lập khác cho kết luận cuối cùng.

Giới hạn dữ liệu: kiểm tra pHash hiện có xác nhận không rò rỉ near-duplicate giữa train và validation, nhưng chưa kiểm tra rò rỉ giữa train và test. Vì vậy, kết quả test cần được hiểu cùng giới hạn này.

### Phạm vi và khả năng tái lập

- Metadata huấn luyện ban đầu có `official_test_evaluated: false` vì tại thời điểm run train kết thúc, test chưa được chạy. Đánh giá test ở trên là lần chạy riêng sau đó.
- Có thể tái lập bước đánh giá bằng `src/evaluate_test.py`; các chỉ số CPU nêu trên đến từ lần chạy thủ công trước khi script này được thêm vào repository.
- Metadata ghi nguồn dữ liệu là Kaggle `sayedgamal99/smoke-fire-detection-yolo`, được chia lại theo `reports/eda/validation_split.json`. Hãy giữ nguyên split này khi so sánh các mô hình tiếp theo.
- Run thực tế được khởi chạy bằng script tiếp tục riêng `src/run_training.py` (đã đưa vào repository từ commit `b250d36`) thay vì `src/train_baseline.py`. Metadata được dựng lại sau run từ `training_state.json`, `args.yaml`, `results.csv` và log console. Vì vậy, run đã có checkpoint và chỉ số nhưng quy trình chưa thể tái lập hoàn toàn chỉ từ mã nguồn hiện tại.
- `git_revision` trong metadata là `86d04e9ca6494e95e78313c568ffb9e94c07474e`; `started_utc` là thời điểm `args.yaml` được ghi, không nhất thiết là thời điểm bắt đầu tiến trình chính xác.

Kiểm tra tính nhất quán của metadata huấn luyện với epoch tốt nhất trong CSV và sự hiện diện của checkpoint bằng:

```powershell
python -m unittest discover -s tests -v
```

Khi so sánh mô hình EDL, giữ nguyên split, seed, kích thước ảnh và giao thức đánh giá; dùng validation để chọn mô hình. Kết quả test đã ghi ở trên là của checkpoint baseline này, không dùng lại tập test để chọn biến thể tiếp theo.

## Chạy nhánh đề xuất YOLO11n + EDL

Kết quả, các lỗi đã sửa và bước tiếp theo của nhánh EDL nằm trong [training-edl.md](training-edl.md). Run chốt là `runs/proposed/yolo11n_edl-3`; các lệnh dưới đây dùng `yolo11n_edl` làm ví dụ, cần thay bằng thư mục run thực tế.

Mã tích hợp nằm trong `src/edl_model.py`; cấu hình pilot nằm trong `configs/edl_train.yaml`. Chạy trên máy có GPU, dataset và trọng số pretrained Ultralytics:

```powershell
python src/train_edl.py --device 0
```

Run mặc định dùng cùng train/validation, seed và ảnh 640 px như baseline. KL weight 1.0 anneal trong 50 epoch là giá trị khảo sát ban đầu, chưa phải cấu hình tối ưu. Validation báo cáo thêm `edl_posterior_class_ece_iou50`, `edl_vacuity_error_auroc_iou50` và mean vacuity; checkpoint tốt nhất vẫn được chọn theo mAP@50:95. Có thể ghi đè pilot bằng `--kl-weight` và `--annealing-epochs`; chỉ chọn theo validation.

Sau khi đã chốt checkpoint EDL bằng validation, đánh giá test bằng cùng evaluator:

```powershell
python src/evaluate_test.py --weights runs/proposed/yolo11n_edl/weights/best.pt --device 0
```

Để suy luận ảnh/video và lưu uncertainty theo từng detection:

```powershell
python src/predict_edl.py --weights runs/proposed/yolo11n_edl/weights/best.pt --source path/to/image-or-video --device 0
```

Các test toán học cho evidence, KL, gradient và AUROC chạy bằng `python -m unittest discover -s tests -v`. Trên máy GPU, chạy thêm smoke test model thật trước khi train dài:

```powershell
$env:RUN_EDL_INTEGRATION = "1"
python -m unittest discover -s tests -p "test_edl_model.py" -v
```

Smoke test này kiểm tra forward/NMS, loss/backward và batch không có positive bằng tensor tổng hợp; không đọc hay đánh giá tập test. Không dùng test split để gỡ lỗi hoặc chỉnh cấu hình.
