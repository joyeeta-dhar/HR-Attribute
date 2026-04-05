# 👥 HR Employee Attrition Predictor

A Streamlit web application that predicts whether an employee is likely to leave the company based on their personal, job-related, and compensation data. This project utilizes a Machine Learning model (Logistic Regression) trained on the IBM HR Analytics Employee Attrition & Performance dataset.

## ✨ Features

- **Interactive UI**: Enter employee data using sliders and dropdowns intuitively.
- **Real-time Predictions**: Provides immediate feedback indicating the probability of employee attrition versus retention.
- **Key Risk Factors**: Identifies and highlights critical conditions (e.g., low income, high overtime, no recent promotions) contributing to the employee's risk of leaving.
- **Engineered Features**: Employs computed features like Income per Level, Tenure Ratio, and average Satisfaction Score internally for robust predictions.

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/joyeeta-dhar/HR-Attribute.git
   cd HR-Attribute
   ```

2. **Install dependencies:**
   Make sure you have Python installed. Then, run the following command to install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```
   The app will automatically open in your default browser.

## 📂 Project Structure

- `app.py`: The main Streamlit application code containing the interactive frontend and inference pipeline.
- `hr_attrition_final_model.pkl`: The trained predictive model (Logistic Regression, ROC-AUC: 0.83).
- `hr_attrition_scaler.pkl`: The StandardScaler object used to normalize input data before prediction.
- `feature_columns.json`: Saved feature structure to ensure inputs match the training data exactly.
- `requirements.txt`: List of required Python packages (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`).

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn
- **Model Serialization**: Joblib

---
*Built with ❤️ for predicting HR attrition.*
