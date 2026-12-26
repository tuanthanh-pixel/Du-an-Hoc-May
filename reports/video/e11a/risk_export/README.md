# E10 · Cảnh báo E8 trên video

Thiết bị NVIDIA GeForce RTX 3050 Laptop GPU. Đã lấy 534 mẫu từ 20 clip ở 1 Hz.
Thời gian suy luận trung bình 83.11 ms, p50 87.79 ms, p95 95.76 ms.
Thông lượng mô hình 12.03 FPS. Cả bước đọc và xử lý đạt 2.12 mẫu/giây, không gồm giao diện.
CPU tiến trình 55.1% theo đơn vị một lõi. RSS lấy mẫu cao nhất 1451.2 MiB. VRAM PyTorch cấp phát cao nhất 58.323 MiB.

- Độ ổn định 0.893 trên 514 cặp liên tiếp. Luôn im lặng cũng có thể đạt độ ổn định 1.
- Báo giả mỗi giờ 236.871 trên 0.02955 giờ nền đã gán nhãn.
- Cảnh báo mới sau mốc khởi phát 0/0 clip. Recall sự kiện N/A. Độ trễ trung vị trên các ca phát hiện N/A.

N/A nghĩa là thiếu dữ liệu phù hợp. Độ trễ tính trên trục thời gian video. Chỉ tính trạng thái cảnh báo toàn ảnh, chưa xác minh vị trí bằng nhãn hộp.

| Clip | Nhóm | Mẫu | Cảnh báo | Đợt | Đổi trạng thái | Cảnh báo đầu (s) | Trễ (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| video_001 | background | 29 | 5 | 2 | 3 | 0.000 | N/A |
| video_002 | background | 17 | 12 | 5 | 8 | 0.000 | N/A |
| video_003 | background | 13 | 0 | 0 | 0 | N/A | N/A |
| video_004 | background | 30 | 0 | 0 | 0 | N/A | N/A |
| video_005 | background | 20 | 0 | 0 | 0 | N/A | N/A |
| video_006 | ongoing | 61 | 60 | 2 | 2 | 0.000 | N/A |
| video_007 | ongoing | 19 | 19 | 1 | 0 | 0.000 | N/A |
| video_008 | ongoing | 14 | 14 | 1 | 0 | 0.000 | N/A |
| video_009 | ongoing | 13 | 10 | 3 | 4 | 0.000 | N/A |
| video_010 | ongoing | 60 | 3 | 3 | 6 | 46.013 | N/A |
| video_011 | ongoing | 60 | 45 | 7 | 13 | 1.001 | N/A |
| video_012 | ongoing | 26 | 26 | 1 | 0 | 0.000 | N/A |
| video_013 | ongoing | 27 | 27 | 1 | 0 | 0.000 | N/A |
| video_014 | ongoing | 41 | 36 | 4 | 6 | 0.000 | N/A |
| video_015 | ongoing | 12 | 12 | 1 | 0 | 0.000 | N/A |
| video_016 | ongoing | 10 | 0 | 0 | 0 | N/A | N/A |
| video_017 | ongoing | 12 | 11 | 2 | 2 | 0.000 | N/A |
| video_018 | unlabeled | 29 | 27 | 3 | 4 | 0.000 | N/A |
| video_019 | unlabeled | 16 | 8 | 4 | 7 | 4.000 | N/A |
| video_020 | unlabeled | 25 | 0 | 0 | 0 | N/A | N/A |
