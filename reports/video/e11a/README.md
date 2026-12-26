# E11a · Lọc cảnh báo theo thời gian

**Chốt E8 để phát cảnh báo đầu tiên.** Giữ `fp_risk` của E7b để người xem đánh giá từng hộp. Nếu bổ sung bỏ phiếu 2/3 vào giao diện, chỉ dùng làm dấu hiệu cảnh báo lặp lại. Không chờ đủ phiếu hay yêu cầu hộp đạt ngưỡng rủi ro để phát cảnh báo đầu. Giao diện E9 hiện tại giữ nguyên.

## So sánh trên cùng 534 mẫu

Ngày 25/12/2026, mã `4d01717`, seed E8 3407. Phát lại 20 clip [E10](../e10/README.md) ở 1 Hz. Mỗi quyết định chỉ dùng dữ liệu đến thời điểm hiện tại. Bộ nhớ được xóa giữa các clip. Giữ ngưỡng điểm ảnh 0,695080. Các tham số lọc được chọn để thăm dò, không qua hiệu chỉnh trên tập độc lập.

| Quy tắc | Đợt báo giả | Mẫu nền báo /109 | Clip đang cháy từng báo /12 | Mẫu báo nhóm đang cháy /355 | Đổi trạng thái /514 | Ổn định |
|---|---:|---:|---:|---:|---:|---:|
| E8 | 7 | 17 | 11 | 263 | 55 | 89,30% |
| EMA, hệ số 0,5 | 3 | 16 | 10 | 260 | 28 | 94,55% |
| Bỏ phiếu 2/3 | 3 | 16 | 11 | 254 | 34 | 93,39% |
| Hai ngưỡng bật/tắt, chênh 0,10 | 6 | 19 | 11 | 268 | 43 | 91,63% |
| Hai mẫu liên tiếp | 3 | 10 | 10 | 237 | 42 | 91,83% |
| Có hộp hiển thị | 5 | 14 | 10 | 232 | 71 | 86,19% |
| Bỏ phiếu 2/3 có hộp | 2 | 14 | 9 | 225 | 40 | 92,22% |
| Có hộp đạt ngưỡng rủi ro | 5 | 8 | 10 | 207 | 70 | 86,38% |
| Bỏ phiếu 2/3 có hộp đạt ngưỡng rủi ro | 2 | 5 | 9 | 199 | 42 | 91,83% |

Độ ổn định tính trên 514 cặp mẫu liên tiếp trong từng clip, gồm cả 3 clip chưa rõ nhãn. Các phép đếm báo giả chỉ xét 5 clip nền với 106,39 giây. Tất cả phương án đều báo ở 2/5 clip nền. Nhóm đang cháy gồm clip đã có khói hoặc lửa ngay khi bắt đầu. Không đủ dữ liệu để tính recall sự kiện, độ trễ từ lúc khởi phát hay độ chính xác định vị.

## Đóng góp riêng của rủi ro hộp E7b

Xét các mẫu đã được E8 cảnh báo. Đối chứng yêu cầu ít nhất một hộp hiển thị ở confidence ≥ 0,25. Bộ lọc yêu cầu thêm ít nhất một hộp hiển thị có `fp_risk ≤ 0,50`. Với bỏ phiếu, áp dụng điều kiện này lên từng phiếu trước khi đếm. Điểm E7b kết hợp ngữ cảnh, hình học, confidence và bất định Beta nên kết quả chưa tách riêng tác động của EDL.

| Khi thêm điều kiện rủi ro | Mẫu nền báo | Đợt báo giả | Mẫu báo ở nhóm đã cháy | Clip đã cháy từng báo |
|---|---:|---:|---:|---:|
| Không bỏ phiếu | 14 → 8 (−42,86%) | 5 → 5 | 232 → 207 (−10,78%) | 10 → 10 |
| Có bỏ phiếu 2/3 | 14 → 5 (−64,29%) | 2 → 2 | 225 → 199 (−11,56%) | 9 → 9 |

- Cả hai cách đều rút ngắn tổng số mẫu nền bị báo, nhưng số đợt báo giả không giảm thêm. Không bỏ phiếu, video_001 tăng từ 1 lên 2 đợt vì cảnh báo bị ngắt quãng, video_002 giảm từ 4 xuống 3 đợt.
- Bộ lọc không làm mất thêm clip đã cháy so với từng đối chứng có hộp. Tuy nhiên, cả hai cách đều làm lùi thời điểm báo đầu trên video_006, video_015 và video_017. Trên video_006, E8 báo ở giây 0, yêu cầu hộp đạt ngưỡng rủi ro báo ở giây 4,004. Khi bỏ phiếu có hộp, thêm bộ lọc làm lùi từ giây 1,001 đến 10,010.
- So với E8, phương án bỏ phiếu có lọc rủi ro giảm từ 17 xuống 5 mẫu nền báo, nhưng cũng giảm từ 11 xuống 9 clip đã cháy từng báo. Hai clip mất cảnh báo là video_009 và video_010. Đối chứng bỏ phiếu có hộp đã mất cả hai trước khi áp dụng ngưỡng rủi ro.

[Đối chiếu từng cặp theo từng clip](box_risk_effects.csv). Cột `change_s` là thời điểm báo đầu sau lọc trừ thời điểm báo đầu của đối chứng, để trống nếu thiếu một trong hai.

![Đối chiếu bốn đoạn video](comparison.svg)

## Điều gì đã thay đổi?

- **Tần suất và thời gian báo giả.** Bỏ phiếu 2/3 giảm 57,14% số đợt nhưng chỉ giảm 5,88% số mẫu nền bị báo. Riêng video_002, 5 đợt gộp thành 2 đợt, tổng cộng vẫn báo 12/17 mẫu. Chuỗi báo dài nhất còn tăng từ 7 lên 11 mẫu.
- **Cảnh báo đầu.** E8 báo ngay mẫu đầu ở 9/12 clip. Bỏ phiếu cần tối thiểu hai phiếu nên không báo ở mẫu đầu. Trên 11 clip cả hai cùng báo, thời điểm báo đầu lùi trung vị 1,001 giây. Video_011 lùi từ 1,001 đến 7,007 giây. Video_010 còn một lần báo ở 48,01 giây, thiếu hộp hiển thị.
- **Ổn định và bỏ sót.** EMA ít đổi trạng thái nhất, nhưng mất toàn bộ cảnh báo trên video_010. Hai mẫu liên tiếp giảm số mẫu báo giả nhiều nhất, cũng mất video_010. Video_016 vẫn chưa báo với bất kỳ quy tắc nào. Chỉ dùng hai ngưỡng bật/tắt giữ thời điểm báo đầu của E8 nhưng tăng số mẫu nền bị báo từ 17 lên 19.
- **Ảnh hưởng tới khối lượng kiểm tra.** E8 chuyển 155 mẫu sang kiểm tra. Khi yêu cầu hộp đạt ngưỡng rủi ro, con số tăng lên 240. Khi thêm bỏ phiếu, con số tăng lên 254. Các mẫu liên tiếp có thể thuộc cùng một cảnh.
- **Phạm vi kết luận.** Không coi giảm số đợt là giảm tương ứng số lần nhận diện sai. Giữ E8 đã khóa, kiểm chứng trên clip nền dài hơn và video có mốc khởi phát trước khi thay quy tắc.

## Dữ liệu và tái lập

Gói `runs/e11a/E11a_results.zip` qua kiểm tra CRC. SHA-256 của 20 clip, checkpoint và hai cấu hình khớp E10. Cả 534 mẫu khớp về chỉ số khung, thời điểm, điểm ảnh, quyết định E8 và số hộp từng lớp. Tổng cộng 629 điểm rủi ro ứng với các hộp hiển thị. Đã tính lại quyết định của hai phương án rủi ro và số đợt từ dữ liệu từng mẫu, đồng thời kiểm tra cả 7 quy tắc cũ cho kết quả giống lượt trước.

- [Kết quả đủ 9 quy tắc](with_risks/metrics.json), [theo clip](with_risks/clips.csv), [theo mẫu](with_risks/frames.csv).
- [Điểm từng hộp gốc](risk_export/frames.csv), [metadata lần chạy bổ sung](risk_export/metrics.json), [7 phương án trên E10 ban đầu](replay/metrics.json).
- [Quy trình, tham số và lệnh tái lập](../../../docs/evaluation/video.md).
