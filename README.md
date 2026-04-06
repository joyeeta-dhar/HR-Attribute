# 👥 HR Employee Attrition Predictor

> 🔍 Predicting employee churn before it happens — powered by machine learning.

---

## 🧩 Business Problem

Employee attrition costs organizations **150–200% of an employee's annual salary** in replacement costs. This project builds a predictive system that identifies at-risk employees early, enabling HR teams to take targeted retention action before it's too late.

🎯 **Target metric:** Reduce reactive attrition by flagging high-risk employees with 79% accuracy.

---

## 📊 Results

| Metric | Score |
|---|---|
| ✅ Model Accuracy | 79% |
| 📈 ROC-AUC Score | 0.83 |
| 🗂️ Dataset Size | 1,470 employees |
| ⚠️ Key Risk Factors | Overtime, Low Income, No Promotion |

---

## 🚀 Approach

1. 📂 **Data Understanding** — IBM HR Analytics dataset (35 features, 1,470 records)
2. ⚙️ **Feature Engineering** — Created `Income_per_Level`, `Tenure_Ratio`, `Avg_Satisfaction_Score` for richer signal
3. 🤖 **Modeling** — Logistic Regression with StandardScaler normalization
4. 🌐 **Deployment** — Interactive Streamlit app for real-time HR decision support

---

## 💡 Key Insights

- Employees with **overtime + low monthly income** showed 3x higher attrition risk
- **No promotion in 3+ years** was the strongest single predictor of attrition
- Feature engineering improved model ROC-AUC by ~6% over baseline

---

## 🛠️ Tech Stack

`Python` `Scikit-Learn` `Streamlit` `Pandas` `NumPy` `Joblib`

---

## ⚡ Run Locally

```bash
git clone https://github.com/joyeeta-dhar/HR-Attribute.git
cd HR-Attribute
pip install -r requirements.txt
streamlit run app.py
```

---

## 🏆 Business Impact

This tool enables HR managers to shift from **reactive** to **proactive** retention strategy — targeting interventions where they matter most, reducing turnover cost and improving team stability.

---

*🔗 Built as part of a data analytics portfolio targeting consulting and analytics roles.*
