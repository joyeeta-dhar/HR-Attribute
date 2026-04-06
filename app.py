import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="HR Attrition Predictor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── CSS Glassmorphism ─────────────────────────────────────────
st.markdown("""
<style>
/* Background */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: #ffffff;
}

/* Glassmorphism Containers */
div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"] {
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-radius: 15px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    padding: 25px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
}

/* Override input text colors to be readable on dark */
.stTextInput > div > div > input, 
.stNumberInput > div > div > input,
.stSelectbox > div > div > div {
    background-color: rgba(0, 0, 0, 0.2) !important;
    color: white !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    border-radius: 8px !important;
}

/* Hover effects */
.stTextInput > div > div > input:focus, 
.stNumberInput > div > div > input:focus,
.stSelectbox > div > div > div:focus {
    border: 1px solid #00d2ff !important;
    box-shadow: 0 0 10px rgba(0, 210, 255, 0.5) !important;
}

/* Slider styling */
.stSlider div[data-testid="stThumbValue"] {
    color: #00d2ff;
}

/* Button Styling */
.stButton > button {
    background: linear-gradient(90deg, #00d2ff 0%, #3a7bd5 100%);
    color: white;
    border-radius: 25px;
    border: none;
    padding: 10px 24px;
    font-size: 18px;
    font-weight: bold;
    box-shadow: 0 4px 15px 0 rgba(0, 210, 255, 0.4);
    transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px 0 rgba(0, 210, 255, 0.6);
    background: linear-gradient(90deg, #3a7bd5 0%, #00d2ff 100%);
    color: white;
}

/* Header Text Gradient */
h1 {
    background: -webkit-linear-gradient(45deg, #00d2ff, #3a7bd5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}
h2, h3 {
    color: #e0e0e0;
}
hr {
    border-top: 1px solid rgba(255,255,255,0.1);
}
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    # If the file hasn't been created/uploaded yet, we need error handling 
    try:
        model   = joblib.load("hr_attrition_final_model.pkl")
        scaler  = joblib.load("hr_attrition_scaler.pkl")
        with open("feature_columns.json") as f:
            columns = json.load(f)
        return model, scaler, columns
    except Exception as e:
        st.error(f"Error loading models. Please ensure model files exist. {e}")
        return None, None, None

model, scaler, feature_columns = load_model()

# ── Header ────────────────────────────────────────────────────
st.markdown("<h1 style='text-align: center; margin-bottom: 0;'>👥 Intelligence Dashboard: HR Attrition Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #a0a0a0; font-size: 1.2rem;'>Advanced AI Analytics predicting employee retention and turnover risk.</p>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Input Form ────────────────────────────────────────────────
st.markdown("### 📋 Employee Profile Definition")

with st.container():
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("<h4 style='color: #00d2ff;'>Personal Info</h4>", unsafe_allow_html=True)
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
        st.markdown("<h4 style='color: #00d2ff;'>Job Details</h4>", unsafe_allow_html=True)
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
        st.markdown("<h4 style='color: #00d2ff;'>Satisfaction & Compensation</h4>", unsafe_allow_html=True)
        monthly_income       = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
        job_satisfaction     = st.selectbox("Job Satisfaction (1=Low, 4=High)", [1, 2, 3, 4])
        environment_sat      = st.selectbox("Environment Satisfaction", [1, 2, 3, 4])
        relationship_sat     = st.selectbox("Relationship Satisfaction", [1, 2, 3, 4])
        work_life_balance    = st.selectbox("Work Life Balance", [1, 2, 3, 4])
        job_involvement      = st.selectbox("Job Involvement", [1, 2, 3, 4])
        stock_option         = st.selectbox("Stock Option Level", [0, 1, 2, 3])

st.markdown("<br>", unsafe_allow_html=True)

with st.container():
    col4, col5 = st.columns(2)
    with col4:
        st.markdown("<h4 style='color: #00d2ff;'>Career History</h4>", unsafe_allow_html=True)
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            total_working_years  = st.slider("Total Working Years", 0, 40, 10)
            years_at_company     = st.slider("Years at Company", 0, 40, 5)
            years_in_role        = st.slider("Years in Current Role", 0, 18, 3)
        with exp_col2:
            years_since_promo    = st.slider("Years Since Promo", 0, 15, 2)
            years_with_manager   = st.slider("Years With Manager", 0, 17, 3)

    with col5:
        st.markdown("<h4 style='color: #00d2ff;'>Performance Metrics</h4>", unsafe_allow_html=True)
        perf_col1, perf_col2 = st.columns(2)
        with perf_col1:
            percent_hike         = st.slider("Salary Hike (%)", 11, 25, 15)
            performance_rating   = st.selectbox("Performance Rating", [3, 4],
                                             format_func=lambda x: {3:"Excellent", 4:"Outstanding"}[x])
        with perf_col2:
            training_times       = st.slider("Training (Last Year)", 0, 6, 3)

# ── Predict Button ────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("🚀 Analyze Attrition Risk", use_container_width=True)

if predict_btn and model is not None:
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
        'IncomePerLevel'          : monthly_income / job_level if job_level else 0,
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
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align: center; color: #00d2ff;'>🎯 Analysis Result</h2>", unsafe_allow_html=True)

    with st.container():
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.markdown("<div style='background: rgba(0,0,0,0.3); padding: 20px; border-radius: 10px;'>", unsafe_allow_html=True)
            if pred == 1:
                st.error("⚠️ HIGH ATTRITION RISK DETECTED")
                st.markdown("<h3 style='color: #ff4b4b; text-align: center;'>This employee is highly likely to leave.</h3>", unsafe_allow_html=True)
            else:
                st.success("✅ LOW ATTRITION RISK")
                st.markdown("<h3 style='color: #00d2ff; text-align: center;'>This employee is likely to stay.</h3>", unsafe_allow_html=True)
                
            st.markdown(f"**Turnover Probability:** `{prob:.1%}`")
            st.progress(float(prob))
            st.markdown(f"**Retention Probability:** `{1-prob:.1%}`")
            st.progress(float(1 - prob))
            st.markdown("</div>", unsafe_allow_html=True)

        with res_col2:
            st.markdown("<div style='background: rgba(0,0,0,0.3); padding: 20px; border-radius: 10px; height: 100%;'>", unsafe_allow_html=True)
            st.markdown("<h3 style='margin-top: 0;'>🔎 Key Risk Factors</h3>", unsafe_allow_html=True)
            risk_factors = []
            if overtime == "Yes":
                risk_factors.append("Burnout Risk: Employee is doing OverTime")
            if monthly_income < 3000:
                risk_factors.append("Compensation: Low monthly income (< $3000)")
            if age < 30:
                risk_factors.append("Demographic: Young employee (higher turnover band)")
            if job_satisfaction <= 2:
                risk_factors.append("Engagement: Low job satisfaction")
            if work_life_balance <= 2:
                risk_factors.append("Wellbeing: Poor work-life balance")
            if years_since_promo > 5:
                risk_factors.append("Growth: No promotion in over 5 years")
            if business_travel == "Travel_Frequently":
                risk_factors.append("Fatigue: Frequent business travel")
            if num_companies > 5:
                risk_factors.append("History: Frequent role changes (job hopper)")

            if risk_factors:
                for r in risk_factors:
                    st.markdown(f"🔸 **{r}**")
            else:
                st.success("✨ No major risk factors detected! The employee profile looks stable.")
            st.markdown("</div>", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666;'>Built by Joyeeta Dhar | Premium HR Dashboard | Model: Logistic Regression </p>", unsafe_allow_html=True)