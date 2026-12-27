# YOLO11n và ước lượng rủi ro báo động giả

Ngày 23/12/2026 · Đề xuất thí nghiệm, chưa chốt phương pháp

## Quyết định đề xuất

Giữ YOLO11n E1 làm ứng viên. Học xác suất ảnh là nền khi YOLO đã sinh ứng viên, dùng xác suất này để phân luồng cảnh báo. Giữ điểm và thứ tự hộp của YOLO để hiển thị. Đánh giá riêng hai việc vì cảnh báo đúng ở mức ảnh có thể đi kèm rất nhiều hộp sai. Chưa dùng bộ lọc kép với vacuity để loại cảnh báo.

## Chẩn đoán

- [Dirichlet](../../../src/edl_model.py) dùng belief mass làm confidence. Với hai lớp, vacuity bằng 1 trừ confidence và belief còn lại. Khi belief còn lại gần 0, điều chỉnh ngưỡng vacuity gần như lặp lại ngưỡng confidence.
- [E1](../../../src/edl_beta.py) đã tách logit. Trong CSV hiện tại, tương quan giữa u và 1 − confidence là 0,507. Tuy nhiên 7.824/7.828 hộp có confidence ≥ 0,1 có |β − 1| < 0,01. Vì 1 − p = βu/2, hai điểm 1 − p và u gần như xếp hạng giống nhau trong vùng này. β ở đây được dựng lại từ p và u, có sai số làm tròn.
- Với 10 khoảng phân vị như [mã hiện tại](../../../src/evaluation/analyze_uncertainty.py), AUROC trung bình trong khoảng là 0,536 cho u và 0,569 cho chính 1 − confidence. Một phần thứ hạng vẫn đến từ chênh lệch confidence trong khoảng. CSV ở máy này có 76.728 hàng, báo cáo cũ có 76.738 hàng. Không ghép hai kết quả như một lần chạy.
- [Tổng hợp E1 và E1c](confidence_controlled_e1_e1c.md) có số liệu ba seed. Thiếu hàng dự đoán E1c để tái tính đối chứng ghép cặp. Thử nghiệm dưới đây chỉ dùng E1 hiện có.

## Thử nghiệm thăm dò

Dùng 3.274 ảnh validation, giữ cả 624 ảnh không có hàng dự đoán. Chia 5 phần theo nhóm pHash, Hamming ≤ 8, seed 3407. Các phần có 211, 581, 675, 625 và 1.182 ảnh. Mỗi ảnh được chấm bởi hồi quy logistic học từ bốn phần còn lại. YOLO đã được chọn checkpoint bằng validation này. Các cách kết hợp điểm đã được thử trên cùng dữ liệu, nên kết quả chỉ giúp chọn hướng nghiên cứu.

Học xác suất ảnh có nhãn khói hoặc lửa với điều kiện có hộp đạt confidence 0,05. Đặt q là xác suất đó, rủi ro ảnh nền là 1 − q. Để thăm dò, cộng logit(q) − logit(confidence lớn nhất) vào logit của từng hộp đạt 0,05. Cách này giữ thứ tự hộp trong ảnh nhưng có thể đẩy nhiều hộp sai qua ngưỡng. Điểm hộp sau điều chỉnh chỉ dùng xếp hạng.

| Đặc trưng | Ảnh nền báo giả tại R 80% | Ảnh nền báo giả tại R 90% | Precision hộp tại R 90% | Recall ảnh chỉ có lửa tại R 90% |
|---|---:|---:|---:|---:|
| Confidence gốc E1 | 23 | 121 | 55,2% | 93,4% |
| Confidence cao nhất, lớp và tương tác | 30 | 105 | 35,6% | 90,7% |
| Như trên và u | 12 | 106 | 35,3% | 91,8% |
| Thêm ngữ cảnh vào mô hình có lớp, bỏ u | 11 | 78 | 34,2% | 90,2% |
| Ngữ cảnh và u | 8 | 70 | 34,1% | 91,8% |

Ngữ cảnh gồm confidence cao thứ hai cùng lớp, confidence cao nhất khác lớp và số hộp có confidence ≥ 0,01. Mẫu số FPR là 1.332 ảnh nền. Recall tính trên 1.942 ảnh dương có ít nhất một hộp đúng được giữ, dùng ghép cặp gốc theo confidence, cùng lớp và IoU ≥ 0,5. Có 183 ảnh chỉ có lửa. Precision hộp tính trên các hộp qua ngưỡng, không phải mAP.

Để so đường cong tại cùng recall, chọn ngưỡng trên toàn bộ dự đoán ngoài phần đã học. Recall thực đạt 80,02% và 90,01%. Đây là phân tích thứ hạng hồi cứu, chưa kiểm tra ngưỡng cố định trên dữ liệu độc lập. Không so trực tiếp với FPR 10,3% trong giao thức hai nửa cũ.

Ở recall 90%, 121 xuống 78 là hiệu ứng kết hợp của việc học điểm cảnh báo và ngữ cảnh. Thêm u chỉ thay đổi 78 xuống 70. Chưa có khoảng tin cậy cho chênh lệch này. Precision hộp và recall ảnh chỉ có lửa đều giảm so với confidence gốc. Khi thử học TP/FP trên mọi hộp bằng cùng họ đặc trưng, FPR tại recall 90% tăng lên khoảng 12% so với 9,08% của confidence gốc. Vì thế nên kiểm tra riêng mục tiêu cảnh báo mức ảnh.

## Thí nghiệm xác nhận đề xuất

1. Giữ nguyên đầu ra YOLO. Dùng một mô hình nhỏ ước lượng rủi ro ảnh nền. Tách ngưỡng cảnh báo khỏi ngưỡng hộp. Với ảnh rủi ro cao, đưa vào diện cần kiểm tra. Đếm riêng alarm tự động, tỷ lệ chuyển kiểm tra, bỏ sót và cảnh báo có hộp đúng. Không tính ca chuyển kiểm tra là tự động phát hiện đúng.
2. Đối chứng cùng checkpoint gồm confidence gốc, ngưỡng theo lớp, mô hình ngữ cảnh không u, mô hình ngữ cảnh có u. Chạy lại với baseline và E1c khi có dữ liệu. Nếu cần dự báo lỗi từng hộp, thêm đặc trưng diện tích, tỉ lệ cạnh, độ đồng thuận hộp trước NMS hoặc đặc trưng vùng ảnh. Học nhãn FP sau NMS như hướng [MetaDetect](https://arxiv.org/abs/2010.01695). Không gọi điểm rủi ro này là bất định epistemic. Xem [Shen và cộng sự, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/hash/c3177be226ee12e34d6ba3b5e6fe6a5b-Abstract-Conference.html).
3. Tách nhóm theo cảnh hoặc pHash giữa phần học rủi ro, phần hiệu chỉnh và chọn ngưỡng, phần đánh giá. Ưu tiên nguồn độc lập chưa dùng chọn YOLO. Nếu dùng validation hiện có, thực hiện kiểm định chéo lồng nhau theo nhóm và ghi rõ giới hạn. Chốt ngưỡng trên phần hiệu chỉnh, báo recall thực đạt trên phần đánh giá. Dùng bootstrap ghép cặp theo nhóm, tính lại ngưỡng trong phần hiệu chỉnh ở mỗi lượt. Kiểm tra riêng ảnh chỉ khói, chỉ lửa, đối tượng nhỏ và từng seed.
4. So FPR tại mục tiêu recall 90% và 80%, Brier score và biểu đồ hiệu chuẩn ở mức ảnh. Ở mức hộp, so AUROC trong cùng khoảng với 1 − confidence, precision và recall từng lớp. Chỉ nhận đóng góp của u khi tốt hơn cùng mô hình bỏ u, với khoảng tin cậy 95% của mức giảm FPR nằm trên 0, đạt recall yêu cầu và các giới hạn suy giảm theo lớp đã chốt trước. Nếu u thất bại, giữ kết quả âm tính và thử độ bất đồng giữa các seed, đối chứng với trung bình confidence cùng số mô hình. Đo độ trễ. Chỉ dùng test đã lọc gần trùng sau khi khóa phương pháp.

## Tái lập bảng trên máy hiện tại

Chạy đoạn Python từ thư mục gốc. Cần CSV và cache pHash cục bộ. Môi trường thử dùng scikit-learn 1.7.2. Đoạn mã chỉ đọc dữ liệu và in kết quả.

```python
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from src.data_tools.split_validation import make_groups, image_category

names = sorted(json.loads(Path("reports/eda/validation_split.json").read_text(
    encoding="utf-8"))["validation_images"])
hashes = json.loads(Path("reports/eda/train_phash.json").read_text(encoding="utf-8"))
groups, _ = make_groups([int(hashes[name], 16) for name in names])
files = [Path("data/val/labels") / (Path(name).stem + ".txt") for name in names]
assert all(path.is_file() for path in files)
cats = np.array([image_category(path) for path in files])
pos = cats != "background"
n = len(names)
d = pd.read_csv("runs/uncertainty_analysis/e1_detection_details.csv")
idx = {name: i for i, name in enumerate(names)}
im = np.array([idx[PureWindowsPath(p).name] for p in d.image])
c, k, u = d.confidence.to_numpy(), d.class_id.to_numpy(), d.u.to_numpy()
tp = (d.result == "TP").to_numpy()
assert (n, int(pos.sum()), len(d)) == (3274, 1942, 76728)
assert np.all(pos[im[tp]]) and np.all((c > 0) & (c < 1)) and np.all(u > 0)
print("Beta near 1:", (d.beta[c >= .1].sub(1).abs() < .01).sum(), (c >= .1).sum())
edges = np.unique(np.quantile(c, np.linspace(0, 1, 11)))
for score in (1 - c, u):
    parts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (c >= lo) & (c <= hi)
        if np.unique(tp[mask]).size == 2:
            parts.append((roc_auc_score(~tp[mask], score[mask]), mask.sum()))
    vals, weights = zip(*parts)
    print("AUROC:", np.average(vals, weights=weights))

def maximum(values, mask):
    out = np.zeros(n)
    np.maximum.at(out, im[mask], values[mask])
    return out

fold = np.full(n, -1)
cv = StratifiedGroupKFold(5, shuffle=True, random_state=3407)
for j, (train, held) in enumerate(cv.split(names, cats, groups)):
    assert set(np.take(groups, train)).isdisjoint(np.take(groups, held))
    fold[held] = j
assert np.all(fold >= 0)
print("Fold sizes:", np.bincount(fold))
top = d.groupby(im).confidence.rank(ascending=False, method="first").to_numpy() == 1
ix = np.flatnonzero(top & (c >= .05))
img = im[ix]
same = np.where(k[ix] == 0, maximum(c, ~top & (k == 0))[img],
                maximum(c, ~top & (k == 1))[img])
other = np.where(k[ix] == 0, maximum(c, k == 1)[img], maximum(c, k == 0)[img])
count = np.bincount(im[c >= .01], minlength=n)[img]
base = [logit(c[ix]), k[ix], logit(c[ix]) * k[ix]]
ctx = [np.log1p(100 * same), np.log1p(100 * other), np.log1p(count)]
beta = [np.log(u[ix])]
models = {"confidence": [], "base": base, "base+u": base + beta,
          "context": base + ctx, "context+u": base + ctx + beta}
for name, features in models.items():
    shift = np.zeros(n)
    if features:
        X = np.column_stack(features)
        for j in range(5):
            ev = fold[img] == j
            lr = LogisticRegression(C=1, max_iter=500).fit(X[~ev], pos[img[~ev]])
            shift[img[ev]] = lr.decision_function(X[ev]) - logit(c[ix[ev]])
    score = expit(logit(c) + shift[im])
    eligible = c >= .05
    for target in (.8, .9):
        hits = maximum(score, eligible & tp)[pos]
        threshold = np.sort(hits)[-int(np.ceil(target * pos.sum()))]
        assert threshold > 0
        selected = eligible & (score >= threshold)
        alarm = maximum(score, selected) > 0
        correct = maximum(score, selected & tp) > 0
        print(name, target, "FP images", alarm[~pos].sum(), "R", correct[pos].mean(),
              "fire only", correct[cats == "fire"].mean(), "P boxes", tp[selected].mean())
```
