# Mô hình phát hiện sớm khói và cháy rừng dựa trên YOLO và Uncertainty-aware Learning

Tên đề tài "Mô hình phát hiện sớm khói và cháy rừng dựa trên YOLO và Uncertainty-aware Learning". Việc đưa Uncertainty-aware Learning (Học nhận thức độ bất định) vào giải quyết đúng bài toán hóc búa nhất của cháy rừng: khói rất mờ, dễ nhầm lẫn với mây, sương mù buổi sáng hoặc bụi, giúp hệ thống biết "khi nào nó không chắc chắn" để tránh báo động giả.

## Dưới đây là lộ trình chi tiết 7 bước được cụ thể hóa cho bài toán Thị giác máy tính (Computer Vision) và đề tài của bạn:

## Bước 1: Xác định bài toán và mục tiêu

Loại bài toán: Phát hiện đối tượng (Object Detection) kết hợp ước lượng độ bất định (Uncertainty Estimation).

Dữ liệu đầu vào (Input): Hình ảnh RGB hoặc các khung hình (frames) trích xuất từ video camera giám sát rừng (kích thước chuẩn hóa, ví dụ: 640x640 pixels).

### Kết quả đầu ra (Output)

Tọa độ khung bao (Bounding box: ).

Nhãn lớp (Smoke - Khói, Fire - Lửa).

Điểm tự tin (Confidence score) kèm theo chỉ số độ bất định (Uncertainty score) (chia làm 2 loại: Aleatoric - nhiễu do môi trường mờ/sương mù, và Epistemic - do mô hình chưa từng gặp dạng khói này).

### Thước đo đánh giá (Metrics)

Độ chính xác phát hiện: mAP@50, mAP@50:95, Precision, Recall (ưu tiên Recall cao để không bỏ sót đám cháy).

Tốc độ: FPS (Frames Per Second - đảm bảo chạy thời gian thực FPS).

Đánh giá độ bất định: ECE (Expected Calibration Error - đo mức độ hiệu chuẩn tự tin), AUROC (đánh giá khả năng phân biệt mẫu nhiễu/mẫu khó nhờ điểm bất định) và tỷ lệ giảm báo động giả (False Positive Rate - FPR).

## Bước 2: Thu thập dữ liệu

Với bài toán thị giác máy tính, bạn không dùng tệp CSV mà thu thập hình ảnh và tệp nhãn (.txt theo định dạng YOLO):

### Nguồn dữ liệu mở chuẩn

D-Fire Dataset: ~21.000 ảnh đa dạng góc nhìn về khói và lửa rừng.

PyroNear / FigLib (HPWREN): Chuyên về ảnh khói mờ ở khoảng cách xa từ tháp canh rừng (cực kỳ hợp để test Uncertainty).

Dữ liệu mẫu khó (Hard Negatives - Rất quan trọng): Thu thập thêm các ảnh không có cháy nhưng dễ gây nhầm lẫn như: sương mù đồi núi buổi sáng, mây bay thấp, ánh nắng hoàng hôn đỏ rực, bụi đường. (Nếu bạn ở khu vực đồi núi như Thái Nguyên, tự quay một đoạn video sương mù buổi sớm làm tập test thực tế).

## Bước 3: Khám phá và chuẩn bị dữ liệu (EDA & Tiền xử lý)

### Khám phá dữ liệu (EDA)

Thống kê số lượng nhãn Smoke vs Fire để kiểm tra mất cân bằng dữ liệu (Class Imbalance).

Phân tích kích thước các bounding box (tỷ lệ đối tượng nhỏ - Small Objects, vì khói mới bùng phát thường chiếm diện tích rất nhỏ trong khung hình).

### Làm sạch dữ liệu

Loại bỏ các ảnh bị hỏng, ảnh trùng lặp hoàn toàn (dùng thư viện imagededup hoặc tính hash ảnh).

Kiểm tra và sửa các nhãn bị vẽ lệch hoặc sai định dạng tọa độ chuẩn hóa .

### Tăng cường dữ liệu (Data Augmentation)

Áp dụng Mosaic, MixUp, thay đổi độ sáng/tương phản (HSV), lật ngang (Horizontal Flip) để mô hình thích nghi với các thời điểm sáng/trưa/chiều tối trong rừng.

Chia tập dữ liệu: Chia theo tỷ lệ 70% Train - 15% Val - 15% Test. Lưu ý: Nếu cắt ảnh từ video, phải chia theo từng video (Group split) để tránh việc các khung hình liền kề nhau xuất hiện ở cả tập Train và Test gây rò rỉ dữ liệu (Data Leakage).

## Bước 4: Chọn mô hình

### Bạn nên xây dựng theo hướng từ cơ bản (Baseline) đến nâng cao (Proposed Model) để có cơ sở so sánh

Mô hình mốc (Baseline): Sử dụng kiến trúc YOLOv11 (bản nano hoặc small) tiêu chuẩn của Ultralytics.

Mô hình đề xuất (YOLO + Uncertainty-aware Learning): Tích hợp cơ chế ước lượng độ bất định vào đầu ra (Detection Head) của YOLO. Có 3 cách tiếp cận phổ biến và hiệu quả nhất hiện nay:

Monte Carlo Dropout (MC-Dropout): Thêm các lớp Dropout vào phần Neck/Head của YOLO. Khi dự đoán, cho ảnh chạy qua mô hình lần (ví dụ ) với Dropout bật, sau đó tính phương sai của tọa độ và xác suất lớp để ra độ bất định.

Gaussian YOLOv3/v8/v11 (Mô hình hóa phân phối Gaussian): Thay đổi hàm mất mát (Loss function) của phần dự đoán tọa độ hộp bao từ điểm cố định sang phân phối chuẩn , trong đó phương sai chính là độ bất định vị trí.

Evidential Deep Learning (EDL): Thay thế hàm Softmax/Sigmoid ở nhánh phân loại bằng phân phối Dirichlet để mô hình tính trực tiếp độ bất định chỉ trong 1 lần suy luận (1-pass forward), giữ nguyên tốc độ FPS cao.

## Bước 5: Huấn luyện mô hình

Thiết lập môi trường & Tái lập: Cố định random seed (cho PyTorch, NumPy, Python) để kết quả thí nghiệm nhất quán.

### Chiến lược huấn luyện

Sử dụng kỹ thuật Transfer Learning (khởi tạo trọng số Pre-trained trên bộ dữ liệu COCO).

Huấn luyện mô hình Baseline trước (khoảng 100 - 150 epochs) để lấy ngưỡng chuẩn.

Tiếp tục huấn luyện mô hình tích hợp Uncertainty với hàm mất mát tùy chỉnh (kết hợp giữa CIoU Loss, BCE/Focal Loss và Uncertainty Loss/KL Divergence).

Sử dụng cơ chế Early Stopping (dừng sớm nếu độ chính xác trên tập Val không tăng sau 20 epochs) để tránh lãng phí tài nguyên GPU.

## Bước 6: Đánh giá và tinh chỉnh

Đánh giá định lượng: So sánh bảng kết quả giữa YOLO gốc và YOLO + Uncertainty trên tập Test (đặc biệt là tập chứa sương mù/mây). Chứng minh rằng mô hình mới giúp giảm đáng kể tỷ lệ báo động giả (FPR).

Trực quan hóa kết quả (Định tính): Xuất hình ảnh dự đoán kèm 2 thông số: Conf (Độ tự tin) và Uncert (Độ bất định). Ví dụ: Khi gặp đám mây trắng, mô hình có thể dự đoán là khói với Conf = 0.65 nhưng Uncert = 0.85 (rất bất định) Hệ thống tự động loại bỏ cảnh báo này!

### Tinh chỉnh (Fine-tuning)

Điều chỉnh ngưỡng lọc kép: Chỉ phát cảnh báo khi Confidence > Threshold_1 VÀ Uncertainty < Threshold_2.

Tối ưu hóa mô hình (export sang định dạng ONNX hoặc TensorRT) để tăng tốc độ suy luận.

## Bước 7: Triển khai và giám sát

### Đóng gói ứng dụng (Demo/MVP)

Xây dựng giao diện trực quan bằng Streamlit hoặc Gradio (cho phép tải video, bật webcam hoặc nhập luồng RTSP từ camera giám sát).

Tích hợp Telegram Bot API: Khi phát hiện khói/lửa có độ chắc chắn cao, tự động chụp ảnh màn hình khoanh vùng và gửi tin nhắn cảnh báo ngay lập tức.

### Giám sát và học chủ động (Active Learning)

Trong quá trình chạy thực tế, những khung hình nào mô hình đưa ra độ bất định cao (High Uncertainty) sẽ được hệ thống tự động lưu lại vào một thư mục riêng.

Định kỳ, con người sẽ gán nhãn lại chính xác các ảnh "khó" này và đưa vào huấn luyện lại (Retrain) để mô hình ngày càng thông minh hơn.

## Bảng tóm tắt công cụ kỹ thuật gợi ý cho bạn

| Thành phần | Công cụ / Thư viện đề xuất |
| --- | --- |
| Ngôn ngữ & Framework | Python, PyTorch, Ultralytics (YOLOv11) |
| Gán nhãn & Quản lý dữ liệu | Roboflow hoặc CVAT |
| Theo dõi quá trình Train | Weights & Biases (WandB) hoặc TensorBoard |
| Triển khai giao diện Demo | Streamlit / Gradio + OpenCV |

## Bảng tổng hợp lựa chọn nhanh

| Tên Dataset | Dung lượng | Số lượng ảnh | Nhãn YOLO sẵn có | Mục đích sử dụng tốt nhất |
| --- | --- | --- | --- | --- |
| D-Fire | ~2.5 GB | ~21.500 ảnh | Có sẵn (Khói & Lửa) | Dùng làm tập Train/Val/Test chính. |
| PyroNear (Pyro-SDIS) | ~3 - 5 GB | ~33.000 - 50.000 ảnh | Có sẵn (Khói) | Bổ sung mẫu khói nhỏ ở xa, tăng độ khó. |
| FIgLib (HPWREN) | >100 GB (bản full) | ~25.000 ảnh | Rất ít (chủ yếu nhãn ảnh) | Lấy ảnh sương mù/mây núi để test báo động giả. |

Ở Bước 2 (Thu thập dữ liệu), tôi khuyên bạn nên chọn bộ D-Fire (khoảng 2.5 GB) làm bộ dữ liệu chính vì dung lượng rất nhẹ, đã có sẵn định dạng nhãn chuẩn cho YOLO và chứa nhiều mẫu nhiễu (mây, sương mù) cực kỳ phù hợp để kiểm chứng thuật toán Uncertainty-aware Learning.

## Dưới đây là chi tiết thông số, dung lượng (GB) và đặc điểm của 3 bộ dữ liệu chuẩn nhất cho đề tài của bạn:

### 1. Bộ dữ liệu D-Fire (Khuyên dùng làm cốt lõi)

Dung lượng: Khoảng 2.5 GB. [1]

Quy mô: 21.527 ảnh (gồm hơn 11.600 ảnh có chứa khói/lửa với 26.557 khung bao bounding box, và gần 10.000 ảnh nền không có cháy chứa mây, sương mù, ánh nắng để chống báo động giả). [1, 2]

Định dạng: Đã được gán nhãn sẵn theo chuẩn .txt của YOLO (Fire và Smoke). [1, 2]

Nguồn tải: Bạn có thể tải trực tiếp qua D-Fire trên GitHub hoặc bản đã chia sẵn tập Train/Val/Test tại Smoke-Fire-Detection-YOLO trên Kaggle. [1, 2]

### 2. Bộ dữ liệu PyroNear / Pyro-SDIS (Chuyên biệt cho khói rừng tầm xa)

Dung lượng: Khoảng 3 GB – 5 GB (tùy phiên bản tải ảnh tĩnh hay kèm chuỗi video).

Quy mô: Bản cập nhật lớn nhất (PYRONEAR-2025) có tới 50.000 ảnh với khoảng 150.000 nhãn khói thu thập từ các tháp canh camera giám sát rừng thực tế tại Pháp, Tây Ban Nha, Chile và Mỹ.

Đặc điểm nổi bật: Các đám khói trong bộ này rất nhỏ, mờ và nằm ở đường chân trời (giai đoạn mới bùng phát), cực kỳ lý tưởng để làm tập kiểm thử (Test) chứng minh khả năng phát hiện sớm và đo độ bất định của mô hình.

Nguồn tải: Truy cập qua pyronear/pyro-dataset trên GitHub hoặc pyronear/pyro-sdis trên Hugging Face. [1, 2, 3]

### 3. Bộ dữ liệu FIgLib (HPWREN - Mở rộng nâng cao)

Dung lượng: Toàn bộ kho lưu trữ gốc lên tới hơn 100 GB (tuy nhiên các bản trích xuất phổ biến dùng để huấn luyện mô hình chỉ nặng khoảng 10 GB – 15 GB).

Quy mô: Gần 25.000 ảnh chụp liên tiếp (time-lapse cách nhau 60 giây) từ các camera cố định trên đỉnh núi ở Nam California trước và sau khi đám cháy bùng phát.

Lưu ý: Đa số ảnh trong bộ gốc chỉ gắn nhãn nhị phân ở mức toàn ảnh (Có khói / Không khói) chứ chưa vẽ đủ bounding box cho từng đám khói, nên bạn chỉ nên trích xuất một phần ảnh nền mây mù từ bộ này để làm dữ liệu kiểm thử độ bất định (Out-of-Distribution test). Có thể xem chi tiết tại trang chủ HPWREN FIgLib. [1, 2, 3, 4]

Uncertainty-aware Learning (Học nhận thức độ bất định) giúp mô hình của bạn biết nói câu "Tôi không chắc chắn lắm, hãy kiểm tra lại" thay vì đoán bừa một cách đầy tự tin khi gặp các hình ảnh mơ hồ như sương mù hay mây trắng.

Để bạn dễ hình dung trước khi bắt tay vào code, hãy bóc tách khái niệm này qua 3 câu hỏi cốt lõi gắn trực tiếp với bài toán phát hiện cháy rừng của bạn:

### 1. Uncertainty-aware Learning là gì? (Vấn đề của AI truyền thống)

### Các mô hình YOLO truyền thống mắc một căn bệnh gọi là "Ảo tưởng tự tin" (Overconfidence)

Khi nhìn thấy một hình ảnh, YOLO buộc phải ép nó vào các nhãn đã học bằng hàm Sigmoid/Softmax.

Ví dụ: Bạn chỉ dạy mô hình 2 lớp là Khói và Lửa. Khi camera quay trúng một đám sương mù buổi sáng, mô hình thấy nó màu trắng, bồng bềnh giống khói nên phán ngay: "Đây là Khói, độ tự tin 85%".

Uncertainty-aware Learning thay đổi cách học của mô hình: Ngoài việc dự đoán nhãn là gì (Khói), mô hình còn phải tính toán thêm một con số thứ hai gọi là Độ bất định (Uncertainty) – đo lường mức độ "nghi ngờ" hoặc "rủi ro" của chính dự đoán đó.

### 2. Nó chia làm 2 loại "nghi ngờ" nào trong bài toán của bạn?

### Trong bài toán giám sát rừng, độ bất định được chia làm 2 loại rất sát với thực tế

| Loại bất định | Bản chất là gì? | Ví dụ thực tế trong rừng của bạn |
| --- | --- | --- |
| 1. Aleatoric Uncertainty<br>(Bất định do dữ liệu/môi trường) | Bản thân hình ảnh đầu vào bị mờ, nhiễu, thiếu thông tin khiến ngay cả con người nhìn bằng mắt thường cũng khó phân biệt. | • Đám khói mới bùng phát ở cách tháp canh 10km, mờ nhòe.<br>• Khói mỏng bay lẫn vào trong sương mù dày đặc.<br>• Camera bị dính nước mưa hoặc quay vào lúc chạng vạng tối. |
| 2. Epistemic Uncertainty<br>(Bất định do kiến thức mô hình) | Mô hình gặp một vật thể/hiện tượng chưa từng thấy trong tập dữ liệu huấn luyện (Out-of-Distribution). | • Mô hình chỉ học khói rừng ban ngày, nay gặp ánh đèn pha xe tải ban đêm chiếu xuyên qua sương.<br>• Đám mây có hình thù kỳ lạ bốc lên từ đỉnh núi.<br>• Khói màu đen đặc từ việc đốt lốp xe/rác thải công nghiệp gần bìa rừng. |

### 3. Nó làm gì và có tác dụng gì trong hệ thống của bạn?

Khi tích hợp vào YOLO, Uncertainty-aware Learning đóng vai trò như một "bộ lọc thông minh thứ hai" nằm ngay sau bước nhận diện, mang lại 3 tác dụng sống còn:

Tác dụng 1: Chặn đứng báo động giả (False Alarm)

YOLO thường: Gặp đám mây trắng Báo Khói (Conf: 0.80) Hú còi báo động giả Kiểm lâm mất công chạy lên núi kiểm tra Lâu dần gây tâm lý "nhờn" cảnh báo.

YOLO + Uncertainty: Gặp đám mây trắng Báo Khói (Conf: 0.80, Uncert: 0.88). Hệ thống thấy độ bất định quá cao (0.88) nên hiểu rằng "Mô hình đang đoán mò thôi" Tự động hủy báo động giả.

Tác dụng 2: Phân luồng xử lý thông minh (Ra quyết định theo mức độ rủi ro)

Thay vì chỉ có 2 trạng thái (Báo động / Im lặng), hệ thống của bạn có thể chia làm 3 kịch bản hành động thực tế:

Chắc chắn cháy (Conf cao + Uncert thấp): Gửi tin nhắn Telegram khẩn cấp kèm còi hú ngay lập tức.

Nghi ngờ cao (Conf cao + Uncert cao - ví dụ sương mù giống khói): Không hú còi vội, chỉ gửi tin nhắn dạng "Cảnh báo nhẹ: Cần cán bộ trực kiểm tra camera số 02" hoặc chờ theo dõi thêm 10 giây xem đám khói có bốc cao lên không.

An toàn (Conf thấp): Bỏ qua.

Tác dụng 3: Tự động thu thập dữ liệu "khó" để nâng cấp AI (Active Learning)

Trong thực tế, dữ liệu quay từ camera rừng rất khổng lồ, bạn không thể ngồi xem hết để gán nhãn lại.

Nhờ có chỉ số Uncertainty, hệ thống sẽ tự động lưu lại những khung hình có độ bất định cao nhất (những ca mà AI bị lúng túng như sương mù, hoàng hôn). Cuối tháng, bạn chỉ cần mở thư mục đó ra, gán nhãn lại đúng vài chục tấm ảnh "khó" này và huấn luyện lại mô hình. AI sẽ khôn lên cực nhanh mà không tốn công sức.
