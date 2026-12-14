# Dự đoán Mức lương Tuyển dụng Ngành IT tại Việt Nam (Hybrid ML)

Dự án xây dựng mô hình Học máy minh bạch, dễ giải thích nhằm ước lượng mức lương (triệu VNĐ/tháng) cho các tin tuyển dụng CNTT tại Việt Nam dựa trên dữ liệu bảng kết hợp văn bản mô tả công việc (JD), kèm ứng dụng web demo bằng Flask.

---

## 1. Nguồn gốc & Quy trình Xây dựng Dataset

Dữ liệu được thu thập trực tiếp từ trang tuyển dụng **TopCV** (nhóm ngành Công nghệ thông tin) bằng **Playwright (Microsoft Edge)** kết hợp **BeautifulSoup** để bóc tách dữ liệu có cấu trúc (`application/ld+json` – `JobPosting`) và nội dung mô tả/yêu cầu công việc.

Quá trình lọc và làm sạch dữ liệu (`crawl.ipynb` → `src/cleaning.py`):

- **Thu thập danh sách:** 2.071 tin tuyển dụng duy nhất (`topcv_list.csv`).
- **Cào chi tiết & cào bù tin lỗi:** Loại các tin lương `"Thỏa thuận"` và lọc sơ bộ nhóm phi IT, thu được **823 `job_id` duy nhất**, trong đó **804 tin** đầy đủ cả JSON-LD lẫn văn bản (`topcv_details.jsonl`).
- **Làm sạch chính thức (`data/processed/topcv_it_clean.csv`):** Khử trùng lặp, loại bỏ tin phi IT/nước ngoài/ngoại lệ, quy đổi ngoại tệ USD → VNĐ, nội suy khoảng lương mở và xóa sạch chuỗi số lương trong văn bản để tránh rò rỉ dữ liệu (Data Leakage).
- **Tập dữ liệu cuối cùng để huấn luyện:** **586 tin tuyển dụng IT sạch**.

---

## 2. Đặc trưng & Các Thuật toán Sử dụng

### Tiền xử lý & Thiết kế Đặc trưng (Hybrid: 1.040 đặc trưng)
Toàn bộ bước biến đổi được đóng gói trong `scikit-learn Pipeline` để chống rò rỉ dữ liệu trong quá trình kiểm định chéo:

- **Đặc trưng bảng (12 cột):**
  - *Biến số (3):* `exp_years` (điền khuyết theo trung vị từng nhóm `seniority` bằng `SeniorityExpImputer`), `desc_word_count`, `req_word_count` — chuẩn hóa bằng `StandardScaler`.
  - *Cờ nhị phân (3):* `has_japanese_req`, `is_english_jd`, `is_multi_location`.
  - *Biến phân loại (6):* `role_group`, `seniority`, `location_clean`, `company_size_clean`, `education_clean`, `work_mode_clean` — mã hóa bằng `OneHotEncoder`.
- **Đặc trưng văn bản (TF-IDF):** Kết hợp `short_text` (Tiêu đề + Kỹ năng + Chuyên môn, tối đa 300 n-gram `(1, 2)`) và `body_text` (Mô tả + Yêu cầu, tối đa 700 n-gram `(1, 2)`).
- **Biến đổi mục tiêu (Target Transform):** Áp dụng căn bậc hai $\sqrt{y}$ thông qua `TransformedTargetRegressor`, giúp giảm độ lệch phân phối lương từ `0.986` xuống `0.077` và loại bỏ hoàn toàn dự đoán lương âm.

### Các thuật toán đã thử nghiệm & đối chứng
Tất cả mô hình đều được đánh giá trên cùng chiến lược **Repeated 5-Fold Cross-Validation (5 fold × 5 lần lặp)**:

1. **OLS Linear Regression (Tabular-only, `raw y` / `sqrt y` / `log1p y`):** Mốc cơ sở chỉ dùng dữ liệu bảng và kiểm chứng hiệu quả biến đổi mục tiêu.
2. **OLS Linear Regression (Hybrid TF-IDF):** Kiểm chứng hiện tượng đa cộng tuyến và quá khớp khi số chiều đặc trưng vượt số mẫu huấn luyện ($p > n$).
3. **OLS + PCA (Principal Component Regression – PCR):** Giảm chiều không giám sát ($k = 30, 60, 100$ và tách riêng PCA văn bản) nhằm khắc phục quá khớp của OLS.
4. **Ridge Regression (`RidgeCV`):** Điều chuẩn L2 ($\alpha \Vert{}w\Vert{}_2^2$) tự động chọn hệ số phạt $\alpha$ tối ưu, thử nghiệm qua 5 tổ hợp đặc trưng (Tabular, Text-only, Skill Flags, Hybrid TF-IDF, Hybrid Full).

---

## 3. Kết quả Thực nghiệm & Mô hình Lựa chọn

| Mô hình (Repeated 5-Fold CV) | MAE (triệu) | RMSE (triệu) | R² | MAE khung đóng | Min Pred |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LinearRegression (Tabular, `raw y`) | 6.13 ± 0.50 | 8.35 ± 0.56 | 0.616 ± 0.054 | 5.49 ± 0.50 | -4.08 |
| LinearRegression (Tabular, `sqrt y`) | 5.86 ± 0.51 | 8.27 ± 0.59 | 0.623 ± 0.055 | 5.14 ± 0.52 | 1.60 |
| LinearRegression (Hybrid TF-IDF, `sqrt y`) | 8.24 ± 0.52 | 10.95 ± 0.69 | 0.336 ± 0.108 | 7.85 ± 0.72 | 0.00 |
| OLS + PCA All (`k=60`, Hybrid, `sqrt y`) | 5.44 ± 0.44 | 7.69 ± 0.61 | 0.674 ± 0.050 | 4.85 ± 0.51 | 1.04 |
| RidgeCV (Tabular-only, `sqrt y`) | 5.85 ± 0.50 | 8.26 ± 0.58 | 0.624 ± 0.053 | 5.13 ± 0.52 | 1.91 |
| **RidgeCV (Hybrid TF-IDF, `sqrt y`)** | **5.24 ± 0.45** | **7.52 ± 0.57** | **0.688 ± 0.044** | **4.65 ± 0.52** | **1.13** |
![So sánh MAE và R2 giữa các mô hình](reports/figures/model_comparison_mae_r2.png)

### Mô hình chốt cuối cùng: `RidgeCV (Hybrid TF-IDF, sqrt y)`
- **Tham số tối ưu:** $\alpha = 2.59$ trên không gian 1.040 đặc trưng (lưu tại `models/ridge_hybrid_salary.joblib`).
- **Lý do vượt trội:**
  - Vượt `LinearRegression (Hybrid)` nhờ phạt L2 chống đa cộng tuyến khi $p > n$.
  - Vượt `OLS + PCA` vì điều chuẩn L2 co mượt trọng số có giám sát theo biến lương thay vì cắt cứng theo phương sai đầu vào, đồng thời giữ nguyên khả năng giải thích trực tiếp từng yếu tố và từ khóa (`has_japanese_req`, `exp_years`, `seniority`, `cloud`, `devops`, `security`...).
- **Phạm vi tin cậy & Hạn chế:** Mô hình dự đoán ổn định ở phân khúc **dưới 40 triệu VNĐ** (chiếm 89% thị trường, trung vị sai số từ `1.79` đến `4.50 triệu`). Ở phân khúc **trên 40 triệu** (`MAE = 12.33 triệu`), sai số chủ yếu đến từ các tin đăng khoảng mở rộng (`"Tới 60–100 triệu"`) và yếu tố ngân sách riêng của từng doanh nghiệp không xuất hiện trong JD.

---

## 4. Cấu trúc Thư mục

```text
it-salary-hybrid-ml/
├── crawl.ipynb                       # Thu thập dữ liệu từ TopCV (Playwright)
├── 02_eda.ipynb                      # Khám phá dữ liệu & kiểm định giả thuyết
├── 03_modeling.ipynb                 # Huấn luyện, đối chứng, phân tích lỗi & lưu mô hình
├── app.py                            # Ứng dụng web demo bằng Flask
├── templates/
│   └── index.html                    # Giao diện nhập JD & giải thích yếu tố kéo lương
├── src/
│   ├── cleaning.py                   # Pipeline làm sạch dữ liệu
│   └── model_utils.py                # SeniorityExpImputer & hàm inv_sqrt cho joblib
├── data/
│   ├── raw/                          # topcv_list.csv, topcv_details.jsonl
│   └── processed/                    # topcv_it_clean.csv (586 mẫu)
└── models/
    └── ridge_hybrid_salary.joblib    # Mô hình RidgeCV đã huấn luyện
```

---

## 5. Hướng dẫn Chạy Web Demo

Cài đặt các thư viện cần thiết (Python 3.11+):

```bash
pip install flask joblib numpy pandas scikit-learn
```

Khởi chạy ứng dụng tại thư mục gốc dự án:

```bash
python app.py
```

Mở trình duyệt tại địa chỉ `http://127.0.0.1:5000` để nhập JD mới hoặc bấm **Điền JD mẫu**, xem mức lương ước lượng, khoảng tham khảo và biểu đồ đóng góp cục bộ ($w_i \cdot x_i$) của từng yếu tố.