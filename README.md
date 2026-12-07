# EEG Single-Trial Classification (Oddball Paradigm - P300)

Dự án nghiên cứu và phân loại tín hiệu điện não đồ (EEG) theo từng thử nghiệm đơn lẻ (single-trial classification) trên bài toán **Oddball Paradigm (P300)** thuộc học phần **Tính toán thần kinh**.

---

## 1. Giới thiệu bài toán & Dữ liệu

- **Bài toán**: Nhận diện và phân loại đáp ứng điện thế liên quan sự kiện (Event-Related Potential - ERP / sóng **P300**) giữa kích thích mục tiêu (**Target**) và kích thích chuẩn (**Standard / Non-target**).
- **Dataset**: [OpenNeuro ds004621](https://openneuro.org/datasets/ds004621)
  - Tác vụ: `task-oddball`
  - Đối tượng: 42 đối tượng (`sub-01` đến `sub-42`), sau kiểm tra chất lượng (QC) giữ lại 39 đối tượng hợp lệ.
  - Tín hiệu: EEG đa kênh (127 kênh, 250 Hz, cửa sổ epoch `-200 ms` đến `+800 ms` quanh kích thích).
- **Các nhánh mô hình**:
  - **ML1**: Spatial Linear (`scripts/training/ml1/`, `notebooks/ml1_spatial_linear.ipynb`)
  - **ML2**: ERP Time-Domain Features + SVM / KNN / GaussianNB (`src/models/ml2_erp.py`, `scripts/training/ml2/`)
  - **ML3**: Hand-crafted EEG Features + XGBoost (`src/models/ml3_xgboost.py`, `scripts/training/ml3/`)
  - **DL1**: Multi-Scale CNN + BiGRU (`src/models/ms_cnn_bigru.py`, `scripts/training/dl1/`)
  - **DL2**: P300-ATCNet (`src/models/p300_atcnet.py`, `scripts/training/dl2/`)

---

## 2. Cấu trúc dự án

Cây thư mục được tổ chức theo **luồng chức năng** từ dữ liệu → mã nguồn lõi → script thực thi → kiểm thử → kết quả & báo cáo:

```text
EEG-mini-project/
├── data/                                 # Dữ liệu local (ignored bởi git)
│   ├── raw/oddball_data/                 # 42 subjects thô tải từ OpenNeuro S3
│   └── processed/                        # Dữ liệu sau tiền xử lý (X_clean.npy, X_no_ica.npy, metadata.csv)
│
├── splits/                               # Tệp chia tập cố định (Single Source of Truth)
│   ├── within_5fold.json
│   ├── loso.json
│   └── cross_5fold.json
│
├── src/                                  # Mã nguồn lõi tái sử dụng (package Python)
│   ├── preprocessing/                    # Pipeline tiền xử lý EEG (pipeline.py)
│   ├── features/                         # Trích xuất đặc trưng (erp_time_features.py, ml3_features.py, ml3_feature_store.py)
│   ├── models/                           # Định nghĩa mô hình (ml2_erp.py, ml3_xgboost.py, ms_cnn_bigru.py, p300_atcnet.py)
│   ├── training/                         # Dataset & Trainer (dataset_dl1/2.py, trainer_dl1/2.py, ml3_training.py)
│   └── evaluation/                       # Metrics, thống kê RQ2, XAI RQ3, handover validation, visualization
│
├── scripts/                              # Script chạy pipeline theo từng giai đoạn
│   ├── data/                             # Tải, audit, khám phá, tiền xử lý, chia tập, tách distractor
│   ├── training/                         # Huấn luyện theo từng nhánh mô hình
│   │   ├── ml1/                          # spatial_linear.py
│   │   ├── ml2/                          # extract_erp_features.py, train_ml2.py
│   │   ├── ml3/                          # extract_ml3_features.py, train_ml3.py
│   │   ├── dl1/                          # train_dl1.py
│   │   └── dl2/                          # train_dl2.py, run_step5_full_train.py
│   ├── evaluation/                       # Đo latency, thống kê RQ2, XAI RQ3, xuất & kiểm tra handover
│   ├── xai_defense/                      # Thực nghiệm kiểm chứng RQ3, Distractor control, CNV & Defense toolkit
│   └── visualization/                    # Xuất biểu đồ bài báo (generate_figures.py, plot_ml2_figures.py, generate_figures_rq3_defense.py)
│
├── notebooks/                            # Toàn bộ Jupyter/Colab notebooks
│   ├── ml1_spatial_linear.ipynb
│   ├── ml3_colab_runner.ipynb
│   └── dl1_colab_runner.ipynb
│
├── tests/                                # Kiểm thử tự động
│   ├── unit/                             # Unit & integration tests (test_*.py)
│   └── smoke/                            # Kiểm thử nhanh dữ liệu & schema bàn giao (smoke_test_data.py, smoke_test_results.py)
│
├── results/                              # Kết quả thực nghiệm
│   ├── checkpoints/                      # Trọng số mô hình (ignored trừ .gitkeep)
│   ├── metrics/                          # Log metrics JSON/CSV theo nhánh (dl2/, ml2/)
│   ├── handover_standard/                # File bàn giao chuẩn hóa (dl2/, ml2/, ml3/)
│   └── figures/paper/                    # Hình ảnh bài báo (PNG 300 DPI + PDF)
│
├── reports/                              # Báo cáo phân tích & kết quả (Markdown)
│   ├── data_audit/                       # DATA_AUDIT_REPORT.md, audit_per_subject.csv
│   ├── experiments/                      # ML2_ERP_RESULTS.md, STEP5_FULL_RESULTS.md
│   └── xai_defense/                      # STEP6..STEP9B (báo cáo XAI RQ3, Distractor, CNV & Defense)
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 3. Cài đặt môi trường

Khuyến nghị Python 3.9 - 3.11 trong môi trường ảo:

```powershell
# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Cài đặt thư viện
pip install -r requirements.txt
```

---

## 4. Quy trình chạy Pipeline

### 4.1. Dữ liệu & Tiền xử lý (`scripts/data/`)

```powershell
# 1. Tải dữ liệu thô từ OpenNeuro S3 về data/raw/oddball_data/
python scripts/data/download_oddball.py

# 2. Kiểm tra dữ liệu & tiền xử lý
python scripts/data/audit_dataset.py
python scripts/data/run_preprocessing.py

# 3. Sinh các tệp chia tập cố định (splits/)
python scripts/data/generate_splits.py
```

### 4.2. Huấn luyện mô hình (`scripts/training/`)

```powershell
# ML2 (ERP features + SVM/KNN/GNB)
python scripts/training/ml2/extract_erp_features.py
python scripts/training/ml2/train_ml2.py

# ML3 (Feature store + XGBoost)
python scripts/training/ml3/extract_ml3_features.py
python scripts/training/ml3/train_ml3.py

# DL1 (MS-CNN-BiGRU — Within, LOSO, CS5 clean & no_ica; thêm --mode pilot để chạy nhanh)
python scripts/training/dl1/train_dl1.py --data-dir data/processed --results-dir results

# DL2 (P300-ATCNet)
python scripts/training/dl2/train_dl2.py
python scripts/training/dl2/run_step5_full_train.py
```

### 4.3. Đánh giá, XAI & Biểu đồ (`scripts/evaluation/`, `scripts/xai_defense/`, `scripts/visualization/`)

```powershell
# Kiểm tra schema bàn giao & chạy thống kê so sánh RQ2
python scripts/evaluation/validate_handover.py
python scripts/evaluation/run_rq2_statistics.py

# Đánh giá chất lượng phân loại của cả 5 mô hình trên các tập test cố định
.\.venv\Scripts\python.exe scripts/evaluation/benchmark_classification_all.py

# Đo độ trễ suy luận cho ML1, ML2, ML3, DL1 và DL2
.\.venv\Scripts\python.exe scripts/evaluation/benchmark_latency_all.py

# Xuất biểu đồ bài báo
python scripts/visualization/generate_figures.py
python scripts/visualization/plot_ml2_figures.py
python scripts/visualization/generate_figures_rq3_defense.py
```

Benchmark RQ1 đọc dự đoán ngoài mẫu từ `results/handover_standard/` và đối chiếu
từng epoch với split cố định. `summary.csv` và `by_subject.csv` báo cáo ROC-AUC,
PR-AUC (average precision), Balanced Accuracy, F1-Target, sensitivity và
specificity cho Within và LOSO, với trọng số bằng nhau cho mỗi người.
`cs5_ablation.csv` tổng hợp riêng kết quả `clean` và `no_ica` qua 5 fold.
Các tệp nằm trong `results/benchmark_runs/classification-*/`.

Benchmark lưu JSON từng nhánh và bảng tổng hợp `summary.csv`, `summary.json` vào
`results/benchmark_runs/latency-*/`. Cả năm nhánh mặc định dùng EEG tổng hợp,
batch size 1 và đầu vào 127 kênh × 251 mẫu. ML1 và ML2 fit trên 128 epoch tổng
hợp rồi đo trên cùng một epoch riêng. CSV có số đo end-to-end và classifier-only
cho ML2. ML3 chạy XGBoost proxy. DL1 và DL2 đo forward pass và có thêm kết quả
CUDA khi PyTorch nhận GPU. Thêm `--recorded-ml` để đo ML1 và ML2 trên EEG thật.

ML1 và ML2 dùng chung bộ epoch sạch trong `data/processed/` do
`scripts/data/run_preprocessing.py` tạo. Có thể đo riêng từng nhánh từ thư mục gốc
của repo.

```powershell
python scripts/evaluation/benchmark_latency_ml1.py
python scripts/evaluation/benchmark_latency_ml2.py
```

ML1 fit xDAWN + Shrinkage LDA và Logistic Regression trên phần train của fold 0
Cross-subject 5-fold rồi đo từng epoch test trên CPU. Kết quả mặc định lưu vào
`results/metrics/ml1/inference_latency_ml1.json`.

---

## 5. Kiểm thử (`tests/`)

```powershell
# Chạy toàn bộ unit tests
pytest tests/unit

# Chạy smoke test kiểm tra schema kết quả bàn giao
pytest tests/smoke/smoke_test_results.py
```
