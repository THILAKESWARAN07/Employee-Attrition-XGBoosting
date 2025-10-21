import streamlit as st
import numpy as np
import joblib
import pandas as pd

# -----------------------------
# Load trained model and LabelEncoders
# -----------------------------
model = joblib.load("xgb_employee_attrition_model.pkl")
le_dict = joblib.load("label_encoders.pkl")

# -----------------------------
# Streamlit App UI
# -----------------------------
st.title("🏢 Employee Attrition Prediction App")
st.write("Predict whether an employee will leave or stay based on HR data using XGBoost.")

st.sidebar.header("Employee Information")

# -----------------------------
# User Input Fields
# -----------------------------
Age = st.sidebar.number_input("Age", 18, 65, 30)
BusinessTravel = st.sidebar.selectbox("Business Travel", 
                                      ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
DailyRate = st.sidebar.number_input("Daily Rate", 100, 1500, 800)
Department = st.sidebar.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
DistanceFromHome = st.sidebar.number_input("Distance From Home (km)", 1, 30, 5)
Education = st.sidebar.slider("Education Level (1–5)", 1, 5, 3)
EducationField = st.sidebar.selectbox("Education Field", 
                                      ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"])
EnvironmentSatisfaction = st.sidebar.slider("Environment Satisfaction (1–4)", 1, 4, 3)
Gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
HourlyRate = st.sidebar.number_input("Hourly Rate", 30, 100, 60)
JobInvolvement = st.sidebar.slider("Job Involvement (1–4)", 1, 4, 3)
JobLevel = st.sidebar.slider("Job Level (1–5)", 1, 5, 2)
JobRole = st.sidebar.selectbox("Job Role", 
                               ["Sales Executive", "Research Scientist", "Laboratory Technician", 
                                "Manufacturing Director", "Healthcare Representative", "Manager", 
                                "Sales Representative", "Research Director", "Human Resources"])
JobSatisfaction = st.sidebar.slider("Job Satisfaction (1–4)", 1, 4, 3)
MaritalStatus = st.sidebar.selectbox("Marital Status", ["Single", "Married", "Divorced"])
MonthlyIncome = st.sidebar.number_input("Monthly Income ($)", 1000, 20000, 5000)
NumCompaniesWorked = st.sidebar.number_input("Number of Companies Worked", 0, 10, 2)
OverTime = st.sidebar.selectbox("OverTime", ["Yes", "No"])
PercentSalaryHike = st.sidebar.slider("Percent Salary Hike", 10, 25, 15)
PerformanceRating = st.sidebar.slider("Performance Rating (1–4)", 1, 4, 3)
RelationshipSatisfaction = st.sidebar.slider("Relationship Satisfaction (1–4)", 1, 4, 3)
StockOptionLevel = st.sidebar.slider("Stock Option Level (0–3)", 0, 3, 1)
TotalWorkingYears = st.sidebar.number_input("Total Working Years", 0, 40, 10)
TrainingTimesLastYear = st.sidebar.slider("Training Times Last Year", 0, 6, 3)
WorkLifeBalance = st.sidebar.slider("Work Life Balance (1–4)", 1, 4, 3)
YearsAtCompany = st.sidebar.number_input("Years At Company", 0, 40, 5)
YearsInCurrentRole = st.sidebar.number_input("Years In Current Role", 0, 20, 3)
YearsSinceLastPromotion = st.sidebar.number_input("Years Since Last Promotion", 0, 15, 1)
YearsWithCurrManager = st.sidebar.number_input("Years With Current Manager", 0, 20, 3)

# -----------------------------
# Default Constant Fields
# -----------------------------
EmployeeCount = 1
EmployeeNumber = 9999
Over18 = 'Y'
StandardHours = 80
MonthlyRate = 10000  # placeholder

# -----------------------------
# Combine into DataFrame
# -----------------------------
data = pd.DataFrame({
    'Age': [Age],
    'BusinessTravel': [BusinessTravel],
    'DailyRate': [DailyRate],
    'Department': [Department],
    'DistanceFromHome': [DistanceFromHome],
    'Education': [Education],
    'EducationField': [EducationField],
    'EmployeeCount': [EmployeeCount],
    'EmployeeNumber': [EmployeeNumber],
    'EnvironmentSatisfaction': [EnvironmentSatisfaction],
    'Gender': [Gender],
    'HourlyRate': [HourlyRate],
    'JobInvolvement': [JobInvolvement],
    'JobLevel': [JobLevel],
    'JobRole': [JobRole],
    'JobSatisfaction': [JobSatisfaction],
    'MaritalStatus': [MaritalStatus],
    'MonthlyIncome': [MonthlyIncome],
    'MonthlyRate': [MonthlyRate],
    'NumCompaniesWorked': [NumCompaniesWorked],
    'Over18': [Over18],
    'OverTime': [OverTime],
    'PercentSalaryHike': [PercentSalaryHike],
    'PerformanceRating': [PerformanceRating],
    'RelationshipSatisfaction': [RelationshipSatisfaction],
    'StandardHours': [StandardHours],
    'StockOptionLevel': [StockOptionLevel],
    'TotalWorkingYears': [TotalWorkingYears],
    'TrainingTimesLastYear': [TrainingTimesLastYear],
    'WorkLifeBalance': [WorkLifeBalance],
    'YearsAtCompany': [YearsAtCompany],
    'YearsInCurrentRole': [YearsInCurrentRole],
    'YearsSinceLastPromotion': [YearsSinceLastPromotion],
    'YearsWithCurrManager': [YearsWithCurrManager]
})

# -----------------------------
# Transform categorical columns using saved LabelEncoders
# -----------------------------
categorical_cols = ['BusinessTravel','Department','EducationField','Gender','JobRole','MaritalStatus','Over18','OverTime']
for col in categorical_cols:
    if col in le_dict:
        data[col] = le_dict[col].transform(data[col])

st.write("### Input Summary")
st.dataframe(data)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Attrition"):
    prediction = model.predict(data)
    probability = model.predict_proba(data)[0][1]

    st.subheader("Prediction Result")
    if prediction[0] == 1:
        st.error(f"⚠️ The employee is **likely to leave** the company. (Confidence: {probability:.2f})")
    else:
        st.success(f"✅ The employee is **likely to stay**. (Confidence: {1 - probability:.2f})")

st.write("---")
st.caption("Built with ❤️ ")
