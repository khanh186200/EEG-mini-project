# RQ1 — Phân loại Frequent và Target từ một trial EEG

*Kết quả phân loại single-trial tốt nhất giữa Frequent (`0`) và Target (`1`) là bao nhiêu?*

**Kết quả chính trên LOSO.** P300-ATCNet đạt **ROC-AUC 0,9778 ± 0,0295**, cao nhất trong 5 mô hình trên 39 người. Mô hình đạt **PR-AUC 0,9167 ± 0,0887**, **Balanced Accuracy 0,9147 ± 0,0633** và **F1-Target 0,7692 ± 0,1162**. Khi tập huấn luyện có các trial khác của chính người được kiểm tra (Within-Subject), XGBoost có ROC-AUC cao nhất với **0,9653 ± 0,0381**. [Bảng tổng hợp trên 39 người](../../results/statistics/rq2/model_summary.csv)

## 1. Mô hình dự đoán điều gì?

Mỗi lần xuất hiện một kích thích, mô hình nhận một đoạn EEG (một epoch) và cho điểm về khả năng kích thích đó là Target. So sánh điểm với ngưỡng quyết định cho một dự đoán duy nhất, Frequent (`0`) hoặc Target (`1`). Việc chấm điểm diễn ra trên từng trial. Tín hiệu P300 có thể nổi rõ khi lấy trung bình nhiều trial nhưng thời điểm đỉnh thay đổi giữa các trial và nhiễu nền cũng có thể tạo đỉnh. Vì vậy, hình ERP trung bình chỉ minh họa tín hiệu sinh lý, còn RQ1 cần kết quả dự đoán trên từng epoch test. [Phân tích độ trễ và nhiễu ở từng trial](ML2_ERP_RESULTS.md)

| Dữ liệu của 39 người | Frequent | Target | Tổng epoch | Frequent / Target |
|---|---:|---:|---:|---:|
| `clean` sau ICA và loại epoch theo ngưỡng 150 µV | 18.036 | 2.850 | 20.886 | 6,33 / 1 |
| `no_ica_no_reject` trước hai bước trên | 19.475 | 3.002 | 22.477 | 6,49 / 1 |

Tập chính dùng các trial Frequent trả lời đúng bằng cách không nhấn nút và các trial Target có đáp ứng đúng. Target chiếm **13,65%** tập sạch. Dự đoán Frequent cho mọi trial sẽ bỏ sót cả 2.850 Target, với Balanced Accuracy **0,50** và F1-Target **0**. Báo cáo dùng các chỉ số phản ánh hiệu năng trên cả hai lớp hoặc trực tiếp trên lớp Target. [Kiểm kê dữ liệu](../data_audit/DATA_AUDIT_REPORT.md) · [Nhãn và đáp ứng hành vi](../data_audit/ODDBALL_TASK_GROUND_TRUTH.md)

Trong `metadata.csv` của tập `clean`, tỷ lệ Frequent/Target theo người dao động từ **5,49:1** ở `sub-36` đến **7,84:1** ở `sub-01`. Khoảng **6,06:1–10,06:1** được báo cáo ở bước kiểm kê theo hành vi trước ICA và loại epoch theo biên độ. [Báo cáo kiểm kê](../data_audit/DATA_AUDIT_REPORT.md)

## 2. Chia dữ liệu và đọc chỉ số

| Giao thức | Tập test trong mỗi lượt | Vai trò trong RQ1 |
|---|---|---|
| Within-Subject, `StratifiedKFold` | Chia riêng trial của từng người thành 5 phần có phân tầng theo nhãn. Mỗi lượt giữ một phần để test. Tổng cộng 39 × 5 = 195 fold. | So sánh cả 5 mô hình khi đã có dữ liệu của người cần dự đoán. |
| Cross-Subject LOSO, `LeaveOneGroupOut` | Giữ toàn bộ trial của một người để test. Dùng 34 người để train và 4 người để validation. Lặp qua 39 người. | So sánh cả 5 mô hình trên người mới. Đây là kết quả chính. |
| Cross-Subject 5-Fold, `StratifiedGroupKFold` | Chia 39 người thành 5 nhóm fold, giữ toàn bộ trial của mỗi người cùng phía khi chia train và test. | Dùng cho tối ưu và đối chứng tiền xử lý `clean` với `no_ica`. |

Các bảng Within và LOSO dùng cùng 20.886 epoch sạch. Với Within, lấy trung bình 5 điểm fold của từng người trước, sau đó tính trung bình và độ lệch chuẩn (SD) giữa 39 người. Với LOSO, mỗi người đóng góp một điểm test. Cách tổng hợp này cho mỗi người trọng số bằng nhau dù số epoch giữ lại khác nhau. Bảng CS5 lấy trung bình qua 5 fold. [Mã tạo tập chia](../../scripts/data/generate_splits.py) · [Kết quả theo fold](../../results/handover_standard)

- **ROC-AUC** là tiêu chí xếp hạng chính trong báo cáo này. Chỉ số đo khả năng cho Target điểm cao hơn Frequent khi xét một cặp trial thuộc hai lớp. Mốc xếp hạng ngẫu nhiên là 0,50.
- **PR-AUC** cho biết mô hình duy trì precision của Target ra sao khi tăng recall. Cả 5 nhánh đều tính chỉ số này bằng average precision (`average_precision_score`). Tỷ lệ Target khoảng 0,1365 là mốc tham chiếu cho toàn tập sạch, còn mốc của mỗi người phụ thuộc tỷ lệ Target riêng.
- **Sensitivity** là tỷ lệ Target được phát hiện. **Specificity** là tỷ lệ Frequent được nhận đúng. **Balanced Accuracy** là trung bình cộng của hai tỷ lệ này nên hai lớp có trọng số bằng nhau.
- **F1-Target** là trung bình điều hòa của precision và recall cho Target. Precision trả lời câu hỏi “Trong các trial máy báo Target, bao nhiêu thật sự là Target?”.

**Quy tắc chọn ngưỡng.** ML2, ML3, DL1 và DL2 tối ưu Balanced Accuracy trên validation với ngưỡng trong khoảng 0,05 đến 0,95, rồi giữ ngưỡng đó khi chấm test. ML1 dùng tiên nghiệm cân bằng cho LDA và cố định ngưỡng xác suất ở 0,5. ROC-AUC và PR-AUC được tính từ điểm dự đoán. Balanced Accuracy, F1-Target, Sensitivity và Specificity được tính từ nhãn dự đoán ở ngưỡng của từng mô hình. [Mã tính chỉ số và chọn ngưỡng](../../src/evaluation/metrics.py) · [Notebook ML1](../../notebooks/ml1_spatial_linear.ipynb)

## 3. Within-Subject — dự đoán trial mới của người đã biết

Mỗi ô là trung bình ± SD giữa 39 người. Số in đậm là trung bình cao nhất trong cột.

| Mô hình | ROC-AUC | Balanced Accuracy | PR-AUC | F1-Target | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| ML1 · xDAWN + LDA | 0,9571 ± 0,0715 | 0,8654 ± 0,0991 | 0,8706 ± 0,1531 | **0,7951 ± 0,1763** | 0,7460 ± 0,1898 | **0,9848 ± 0,0122** |
| ML2 · ERP + SVM | 0,9466 ± 0,0608 | 0,8724 ± 0,0693 | 0,8353 ± 0,1389 | 0,7186 ± 0,1385 | 0,8315 ± 0,0933 | 0,9134 ± 0,0568 |
| ML3 · XGBoost | **0,9653 ± 0,0381** | 0,8944 ± 0,0491 | 0,8757 ± 0,1066 | 0,7605 ± 0,0985 | 0,8576 ± 0,0685 | 0,9312 ± 0,0434 |
| DL1 · MS-CNN + BiGRU | 0,9595 ± 0,0462 | 0,8996 ± 0,0591 | 0,8717 ± 0,1130 | 0,7903 ± 0,1107 | 0,8500 ± 0,0908 | 0,9492 ± 0,0346 |
| DL2 · P300-ATCNet | 0,9622 ± 0,0446 | **0,9036 ± 0,0621** | **0,8804 ± 0,1192** | 0,7884 ± 0,1285 | **0,8671 ± 0,0854** | 0,9402 ± 0,0501 |

Trong Within-Subject, P300-ATCNet đạt Balanced Accuracy cao nhất (0,9036). Với ngưỡng 0,5, xDAWN + LDA đạt F1-Target (0,7951) và Specificity (0,9848) cao nhất, đồng thời có Sensitivity thấp nhất (0,7460). [Biểu đồ phân phối ROC-AUC và Balanced Accuracy (Fig. 3)](../../results/figures/paper/fig3_benchmark_rq1_rq2.png)

## 4. Cross-Subject LOSO — dự đoán cho người mới

| Mô hình | ROC-AUC | Balanced Accuracy | PR-AUC | F1-Target | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| ML1 · xDAWN + LDA | 0,9374 ± 0,0556 | 0,8610 ± 0,0790 | 0,7874 ± 0,1525 | 0,6836 ± 0,1173 | 0,8117 ± 0,1587 | 0,9103 ± 0,0479 |
| ML2 · ERP + SVM | 0,9330 ± 0,0551 | 0,8515 ± 0,0772 | 0,7654 ± 0,1493 | 0,6277 ± 0,1204 | 0,8410 ± 0,1608 | 0,8620 ± 0,0773 |
| ML3 · XGBoost | 0,9709 ± 0,0296 | 0,8922 ± 0,0634 | 0,8746 ± 0,1040 | 0,7086 ± 0,1233 | 0,8963 ± 0,1320 | 0,8881 ± 0,0960 |
| DL1 · MS-CNN + BiGRU | 0,9746 ± 0,0320 | 0,9088 ± 0,0674 | 0,9064 ± 0,0913 | **0,7758 ± 0,1117** | 0,8832 ± 0,1415 | **0,9343 ± 0,0579** |
| DL2 · P300-ATCNet | **0,9778 ± 0,0295** | **0,9147 ± 0,0633** | **0,9167 ± 0,0887** | 0,7692 ± 0,1162 | **0,9066 ± 0,1268** | 0,9229 ± 0,0631 |

**P300-ATCNet dẫn đầu theo cả ROC-AUC và Balanced Accuracy.** Mô hình đứng thứ hai theo ROC-AUC là MS-CNN + BiGRU (0,9746), chênh khoảng 0,0032. Độ lớn của chênh lệch này mô tả thứ hạng trên mẫu 39 người. Kết luận về ý nghĩa thống kê cần dựa vào so sánh ghép cặp theo người (trong kiểm định Friedman + Wilcoxon hiệu chỉnh Holm, chênh lệch ROC-AUC giữa P300-ATCNet và MS-CNN + BiGRU có `p_Holm = 0,0633`, chưa đủ bằng chứng phân biệt thống kê ở mức α = 0,05). [Kiểm định ghép cặp theo người](../../results/statistics/rq2/RQ2_REPORT.md) · [Biểu đồ so sánh 5 mô hình (Fig. 3)](../../results/figures/paper/fig3_benchmark_rq1_rq2.png) · [Đường cong ROC và PR LOSO (Fig. 3b)](../../results/figures/paper/fig3b_roc_pr_curves.png)

Ở ngưỡng đã chọn, các tỷ lệ trung bình của P300-ATCNet tương ứng với việc phát hiện khoảng **91 trên 100 Target** và báo nhầm khoảng **8 trên 100 Frequent**. Vì Frequent nhiều hơn Target, số lần báo nhầm vẫn ảnh hưởng đến F1-Target dù ROC-AUC cao. Hiệu năng cũng thay đổi theo người. Chẳng hạn, F1-Target của P300-ATCNet đạt 0,9059 ở `sub-31` và 0,4409 ở `sub-07`. Các số trung bình trong bảng là mô tả cho cả nhóm. [Điểm theo người, bảng 4](STEP5_FULL_RESULTS.md)

## 5. Cross-Subject 5-Fold — ảnh hưởng của tiền xử lý

Mỗi cặp cột là kết quả của cùng mô hình trên hai phiên bản dữ liệu. Dấu “—” biểu thị bộ kết quả theo fold trong repo chỉ có bản `clean` cho XGBoost.

| Mô hình | ROC-AUC clean | ROC-AUC no_ica | PR-AUC clean | PR-AUC no_ica | F1-Target clean | F1-Target no_ica |
|---|---:|---:|---:|---:|---:|---:|
| ML1 · xDAWN + LDA | 0,9249 | 0,9128 | 0,7369 | 0,6894 | 0,6666 | 0,6307 |
| ML2 · ERP + SVM | 0,9233 | 0,9241 | 0,7298 | 0,7345 | 0,6441 | 0,5879 |
| ML3 · XGBoost | 0,9571 | — | 0,8339 | — | 0,7141 | — |
| DL1 · MS-CNN + BiGRU | 0,9679 | 0,9599 | 0,8823 | 0,8566 | 0,7842 | 0,7328 |
| DL2 · P300-ATCNet | 0,9680 | 0,9577 | 0,8834 | 0,8615 | 0,7780 | 0,7248 |

**ML1** so sánh hai phiên bản trên đúng 20.886 trial ghép theo `trial_uid`, với cùng fold và cùng nhãn. ROC-AUC tăng từ 0,9128 lên 0,9249 khi áp dụng ICA trên tập trial này. [Notebook ML1](../../notebooks/ml1_spatial_linear.ipynb)

**ML2, DL1 và DL2** dùng 22.477 epoch ở nhánh `no_ica` và 20.886 epoch ở nhánh `clean`. Với P300-ATCNet, PR-AUC tăng 0,0219 và F1-Target tăng 0,0532. Các chênh lệch của ba mô hình này gộp tác động của ICA và việc loại 1.591 epoch. [Kết quả CS5 theo fold](../../results/handover_standard) · [Đối chứng ML2](ML2_ERP_RESULTS.md) · [Kết quả DL2](STEP5_FULL_RESULTS.md)

## 6. Phạm vi kết luận

Kết quả áp dụng cho phân loại offline từng epoch đã tiền xử lý. Trong LOSO, việc huấn luyện bộ phân loại và tối ưu ngưỡng chỉ dùng dữ liệu từ những người khác. Bước ICA được fit trên tín hiệu liên tục của từng người trước khi chia fold. Nhãn Target đi kèm phản ứng nhấn nút, nên kết quả của RQ1 mô tả khả năng phân biệt hai loại trial trong tác vụ Oddball. Việc xác định phần đóng góp của P300 và hoạt động liên quan đến vận động cần thí nghiệm đối chứng. [Mã tiền xử lý](../../src/preprocessing/pipeline.py) · [Mô tả tác vụ](../data_audit/ODDBALL_TASK_GROUND_TRUTH.md)

## Tái tạo bảng kết quả

Từ thư mục gốc của repo, chạy benchmark để đối chiếu dự đoán với split cố định và xuất lại bảng chỉ số.

```powershell
.\.venv\Scripts\python.exe scripts/evaluation/benchmark_classification_all.py
```

`summary.csv` chứa bảng Within và LOSO, `by_subject.csv` chứa chỉ số theo người, và `cs5_ablation.csv` chứa kết quả theo biến thể tiền xử lý. Các tệp nằm trong `results/benchmark_runs/classification-*/`. [Mã benchmark RQ1](../../scripts/evaluation/benchmark_classification_all.py)
