# Sentiment Analysis of E-commerce Product Reviews with Machine Learning

> Phân tích cảm xúc đánh giá sản phẩm trên thương mại điện tử bằng học máy
> Course project – *Business Intelligence (Kinh doanh thông minh)*, Hanoi University of Industry (HaUI), School of Economics, 2026.

A 3-class sentiment classifier (**Negative / Neutral / Positive**) for Amazon product reviews, built with a TF-IDF + SMOTE pipeline and a comparison of three classical ML models.

## Highlights

- **Data:** 5,599 Amazon Fine Food reviews (sample), labelled from star ratings (1–2 → Negative, 3 → Neutral, 4–5 → Positive).
- **Pipeline:** text cleaning → stopword removal → TF-IDF (5,000 features, unigrams + bigrams) → stratified 80/20 split → **SMOTE on the training set only** (avoids data leakage).
- **Models:** Logistic Regression, Random Forest (200 trees), Linear SVM.
- **Best model:** Logistic Regression – 79.2% accuracy, 79.9% weighted F1.
- **Interpretability:** top-weighted words per class extracted from Logistic Regression coefficients (e.g. *disappointed, terrible* → Negative; *okay, however* → Neutral; *great, delicious, love* → Positive).
- **Business recommendations:** automated review monitoring, product-quality insights, marketing and catalogue decisions (see the report).

## Results

| Model | Accuracy | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| **Logistic Regression** | **79.20%** | **80.63%** | **79.20%** | **79.86%** |
| SVM (LinearSVC) | 78.84% | 78.45% | 78.84% | 78.64% |
| Random Forest | 78.48% | 73.24% | 78.48% | 74.25% |

*Precision / Recall / F1 are weighted averages on the 1,120-review test set.*

**Note on class imbalance:** the data is heavily skewed (Positive 4,320 · Negative 844 · Neutral 435). Even with SMOTE, the Neutral class remains hard to predict (per-class F1 ≈ 0.30 for Logistic Regression vs. ≈ 0.89 for Positive), which is the main limitation of the current approach.

## Repository structure

```
.
├── data/
│   └── amazon_reviews_sample.csv      # 5,599 reviews (Amazon Fine Food Reviews sample)
├── notebooks/
│   └── sentiment_analysis.ipynb       # full pipeline: EDA → preprocessing → models → evaluation
├── reports/
│   └── Bao_cao_KDTM_Nhom_8.docx       # full project report (Vietnamese)
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/<your-username>/amazon-review-sentiment-analysis.git
cd amazon-review-sentiment-analysis
pip install -r requirements.txt
cd notebooks
jupyter notebook sentiment_analysis.ipynb
```

The notebook downloads the NLTK English stopword list automatically on first run.

## Tech stack

Python · pandas · NumPy · NLTK · scikit-learn · imbalanced-learn (SMOTE) · matplotlib · seaborn

## Dataset

The data is a sample of the public **Amazon Fine Food Reviews** dataset (McAuley & Leskovec, 2013), used here for educational purposes. Please refer to the original source for its terms of use.

## Team

Group 8 – Supervisor: Dr. Trần Hùng Cường

- Đào Văn Duy
- Nguyễn Gia Vũ Hưng
- Trần Duyên Quyết

---

## 🇻🇳 Tóm tắt (Tiếng Việt)

Đề tài xây dựng mô hình phân loại cảm xúc (Tiêu cực / Trung lập / Tích cực) cho đánh giá sản phẩm Amazon bằng TF-IDF, SMOTE và ba mô hình học máy (Logistic Regression, Random Forest, SVM). Logistic Regression cho kết quả tốt nhất với độ chính xác 79,2% và F1-score 79,86%. Chi tiết phương pháp, kết quả và khuyến nghị cho doanh nghiệp xem tại `reports/Bao_cao_KDTM_Nhom_8.docx`.
