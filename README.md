# 📉 Customer Churn Prediction — Logistic Regression & Random Forest

Predicting customer churn for a telecom company using demographic, service usage, contract, and billing features, with a comparative evaluation of two classification models.

## 📌 Overview

Customer churn prediction helps businesses identify at-risk customers before they leave. This project builds and compares **Logistic Regression** and **Random Forest** classifiers on the IBM Telco Customer Churn dataset.

## 📊 Dataset

- **Source**: IBM Telco Customer Churn dataset
- **Records**: 7,043 customers, 21 columns
- **Target**: `Churn` (Yes/No)
- **Features**: gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges

## 🛠️ Workflow

1. **Data Inspection** — shape, dtypes, describe, info
2. **Data Cleaning**
   - Fixed `TotalCharges` (stored as text with hidden blanks for new customers) — converted to numeric, filled missing values with 0
   - Dropped `customerID` (no predictive value); no duplicates or outliers found
3. **Data Analytics** — groupby, pivot tables, value counts
4. **EDA** — univariate, bivariate, and multivariate analysis
5. **Encoding** — binary columns label-encoded, multi-category service/contract columns one-hot encoded
6. **Feature Engineering** — created `Avg_Monthly_Spend` (TotalCharges / tenure)
7. **Feature Selection** — used the **chi2 statistical test**; dropped 3 insignificant features (`gender`, `PhoneService`, `MultipleLines_No phone service`)
8. **Train-Test Split & Scaling** — 80/20 stratified split (to preserve class balance), `StandardScaler`
9. **Model Training** — Logistic Regression & Random Forest (comparative)

## 📈 Results

| Metric | Logistic Regression | Random Forest (tuned) |
|---|---|---|
| Train Accuracy | 0.806 | 0.822 |
| Test Accuracy | 0.806 | 0.805 |

- **Logistic Regression** showed no overfitting from the start (Train ≈ Test) — a stable, well-generalized fit.
- **Random Forest**, by default, **overfit heavily** (Train: 0.998, Test: 0.791). After pruning (`max_depth=8`, `min_samples_split=20`, `min_samples_leaf=10`), Train/Test accuracy came much closer together and test performance improved.
- Both models converge to similar test accuracy (~0.805) after tuning — suggesting churn in this dataset follows largely linear, additive patterns (e.g., month-to-month contracts, high monthly charges, low tenure) that Logistic Regression captures nearly as well as an ensemble model.

**Evaluation metrics used**: Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC (in addition to accuracy).

## 🚀 Future Improvements

- Tune Random Forest with `GridSearchCV`/`RandomizedSearchCV` instead of manual settings
- Handle class imbalance (~73% No / ~27% Yes) using `class_weight='balanced'` or SMOTE to improve Recall on churners
- Try Gradient Boosting models (XGBoost/LightGBM)
- Use k-fold cross-validation for more reliable performance estimates
- Analyze feature importances/coefficients to identify top churn drivers for business use
- Tune the classification threshold to better balance Precision vs Recall based on business needs

## 🧰 Tech Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
