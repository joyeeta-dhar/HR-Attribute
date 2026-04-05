import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="HR Attrition Predictor",
    page_icon="👥",
    layout="wide"
)

# ── Load Model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model   = joblib.load("hr_attrition_final_model.pkl")
    scaler  = joblib.load("hr_attrition_scaler.pkl")
    with open("feature_columns.json") as f:
        columns = json.load(f)
    return model, scaler, columns

model, scaler, feature_columns = load_model()

# ── Header ────────────────────────────────────────────────────
st.title("👥 HR Employee Attrition Predictor")
st.markdown("Predict whether an employee is likely to leave the company.")
st.markdown("---")

# ── Input Form ────────────────────────────────────────────────
st.subheader("📋 Enter Employee Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Personal Info**")
    age              = st.slider("Age", 18, 60, 30)
    gender           = st.selectbox("Gender", ["Male", "Female"])
    marital_status   = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    education        = st.selectbox("Education Level", [1, 2, 3, 4, 5],
                                     format_func=lambda x: {
                                         1:"Below College", 2:"College",
                                         3:"Bachelor", 4:"Master", 5:"Doctor"}[x])
    education_field  = st.selectbox("Education Field",
                                     ["Life Sciences", "Medical", "Marketing",
                                      "Technical Degree", "Human Resources", "Other"])
    distance         = st.slider("Distance From Home (km)", 1, 30, 5)

with col2:
    st.markdown("**Job Info**")
    department       = st.selectbox("Department",
                                     ["Sales", "Research & Development", "Human Resources"])
    job_role         = st.selectbox("Job Role",
                                     ["Sales Executive", "Research Scientist",
                                      "Laboratory Technician", "Manufacturing Director",
                                      "Healthcare Representative", "Manager",
                                      "Sales Representative", "Research Director",
                                      "Human Resources"])
    job_level        = st.selectbox("Job Level", [1, 2, 3, 4, 5])
    business_travel  = st.selectbox("Business Travel",
                                     ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    overtime         = st.selectbox("OverTime", ["Yes", "No"])
    num_companies    = st.slider("Number of Companies Worked", 0, 10, 2)

with col3:
    st.markdown("**Satisfaction & Compensation**")
    monthly_income       = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
    job_satisfaction     = st.selectbox("Job Satisfaction (1=Low, 4=High)", [1, 2, 3, 4])
    environment_sat      = st.selectbox("Environment Satisfaction", [1, 2, 3, 4])
    relationship_sat     = st.selectbox("Relationship Satisfaction", [1, 2, 3, 4])
    work_life_balance    = st.selectbox("Work Life Balance", [1, 2, 3, 4])
    job_involvement      = st.selectbox("Job Involvement", [1, 2, 3, 4])
    stock_option         = st.selectbox("Stock Option Level", [0, 1, 2, 3])

st.markdown("---")

col4, col5, col6 = st.columns(3)
with col4:
    st.markdown("**Experience**")
    total_working_years  = st.slider("Total Working Years", 0, 40, 10)
    years_at_company     = st.slider("Years at Company", 0, 40, 5)
    years_in_role        = st.slider("Years in Current Role", 0, 18, 3)
    years_since_promo    = st.slider("Years Since Last Promotion", 0, 15, 2)
    years_with_manager   = st.slider("Years With Current Manager", 0, 17, 3)

with col5:
    st.markdown("**Performance**")
    percent_hike         = st.slider("Percent Salary Hike", 11, 25, 15)
    performance_rating   = st.selectbox("Performance Rating", [3, 4],
                                         format_func=lambda x: {3:"Excellent", 4:"Outstanding"}[x])
    training_times       = st.slider("Training Times Last Year", 0, 6, 3)

# ── Predict Button ────────────────────────────────────────────
st.markdown("---")
predict_btn = st.button("🔍 Predict Attrition Risk", use_container_width=True)

if predict_btn:
    # Build input dict
    input_dict = {
        'Age'                     : age,
        'DistanceFromHome'        : distance,
        'Education'               : education,
        'EnvironmentSatisfaction' : environment_sat,
        'JobInvolvement'          : job_involvement,
        'JobLevel'                : job_level,
        'JobSatisfaction'         : job_satisfaction,
        'MonthlyIncome'           : monthly_income,
        'NumCompaniesWorked'      : num_companies,
        'PercentSalaryHike'       : percent_hike,
        'PerformanceRating'       : performance_rating,
        'RelationshipSatisfaction': relationship_sat,
        'StockOptionLevel'        : stock_option,
        'TotalWorkingYears'       : total_working_years,
        'TrainingTimesLastYear'   : training_times,
        'WorkLifeBalance'         : work_life_balance,
        'YearsAtCompany'          : years_at_company,
        'YearsInCurrentRole'      : years_in_role,
        'YearsSinceLastPromotion' : years_since_promo,
        'YearsWithCurrManager'    : years_with_manager,
        # Engineered features
        'IncomePerLevel'          : monthly_income / job_level,
        'TenureRatio'             : years_at_company / (total_working_years + 1),
        'SatisfactionScore'       : (job_satisfaction + environment_sat +
                                     relationship_sat + work_life_balance) / 4,
        'IsOverTime'              : 1 if overtime == "Yes" else 0,
        'LowIncome'               : 1 if monthly_income < 3000 else 0,
        'YoungEmployee'           : 1 if age < 30 else 0,
    }

    # One-hot encode categoricals to match training
    cat_inputs = {
        'BusinessTravel' : business_travel,
        'Department'     : department,
        'EducationField' : education_field,
        'Gender'         : gender,
        'JobRole'        : job_role,
        'MaritalStatus'  : marital_status,
        'OverTime'       : overtime,
    }

    input_df = pd.DataFrame([input_dict])
    cat_df   = pd.DataFrame([cat_inputs])
    cat_encoded = pd.get_dummies(cat_df, drop_first=True)

    full_input = pd.concat([input_df, cat_encoded], axis=1)
    full_input = full_input.reindex(columns=feature_columns, fill_value=0).astype(int)

    # Scale and predict
    scaled  = scaler.transform(full_input)
    pred    = model.predict(scaled)[0]
    prob    = model.predict_proba(scaled)[0][1]

    # ── Show Result ───────────────────────────────────────────
    st.markdown("## 🎯 Prediction Result")

    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        if pred == 1:
            st.error("⚠️ HIGH ATTRITION RISK")
            st.markdown("### This employee is likely to **leave**")
        else:
            st.success("✅ LOW ATTRITION RISK")
            st.markdown("### This employee is likely to **stay**")

    with res_col2:
        st.metric("Attrition Probability", f"{prob:.1%}")
        st.progress(float(prob))

    with res_col3:
        st.metric("Retention Probability", f"{1-prob:.1%}")
        st.progress(float(1 - prob))

    # Risk factors
    st.markdown("### 🔎 Key Risk Factors")
    risk_factors = []
    if overtime == "Yes":
        risk_factors.append("⚠️ Employee is doing OverTime")
    if monthly_income < 3000:
        risk_factors.append("⚠️ Low monthly income (< $3000)")
    if age < 30:
        risk_factors.append("⚠️ Young employee (higher attrition age group)")
    if job_satisfaction <= 2:
        risk_factors.append("⚠️ Low job satisfaction")
    if work_life_balance <= 2:
        risk_factors.append("⚠️ Poor work-life balance")
    if years_since_promo > 5:
        risk_factors.append("⚠️ No promotion in over 5 years")
    if business_travel == "Travel_Frequently":
        risk_factors.append("⚠️ Frequent business travel")
    if num_companies > 5:
        risk_factors.append("⚠️ Has worked at many companies (job hopper)")

    if risk_factors:
        for r in risk_factors:
            st.warning(r)
    else:
        st.success("✅ No major risk factors detected!")

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("Built with ❤️ using IBM HR Dataset | Model: Logistic Regression | ROC-AUC: 0.83")