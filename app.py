import streamlit as st
import joblib
import pandas as pd
import os
import base64

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="Employee Attrition Prediction",
    layout="wide"
)

st.title("👩‍💼 Employee Attrition Prediction System")
st.markdown("### Predict employee attrition risk using XGBoost Model")


def add_bg_from_local(image_file):
    if not os.path.exists(image_file):
        st.warning(f"Background image not found: {image_file}")
        return
    with open(image_file, "rb") as file:
        encoded = base64.b64encode(file.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(0, 0, 0, 0.2), rgba(0, 0, 0, 0.2)), url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

current_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(current_dir, "E:\github\Employee_Attrition\images (1).jpeg")

add_bg_from_local(image_path)
# ---------------- LOAD MODEL ---------------- #
@st.cache_resource
def load_model():
    return joblib.load("attrition_model.pkl")

model = load_model()

# ================= INPUT SECTION ================= #

col1, col2, col3 = st.columns(3)

with col1:
    Age = st.slider("Age", 18, 60, 30)
    DailyRate = st.number_input("Daily Rate", 100, 2000, 800)
    DistanceFromHome = st.slider("Distance From Home", 1, 30, 5)
    Education = st.selectbox("Education (1-5)", [1,2,3,4,5])
    HourlyRate = st.number_input("Hourly Rate", 10, 150, 50)
    MonthlyIncome = st.number_input("Monthly Income", 1000, 50000, 10000)
    MonthlyRate = st.number_input("Monthly Rate", 1000, 30000, 15000)
    NumCompaniesWorked = st.slider("Num Companies Worked", 0, 10, 2)
    PercentSalaryHike = st.slider("Percent Salary Hike", 0, 30, 15)
    TotalWorkingYears = st.slider("Total Working Years", 0, 40, 10)

with col2:
    TrainingTimesLastYear = st.slider("Training Times Last Year", 0, 10, 2)
    YearsAtCompany = st.slider("Years At Company", 0, 40, 5)
    YearsInCurrentRole = st.slider("Years In Current Role", 0, 20, 3)
    YearsSinceLastPromotion = st.slider("Years Since Last Promotion", 0, 15, 1)
    YearsWithCurrManager = st.slider("Years With Current Manager", 0, 20, 3)

    JobLevel = st.selectbox("Job Level", [1,2,3,4,5])
    StockOptionLevel = st.selectbox("Stock Option Level", [0,1,2,3])
    PerformanceRating = st.selectbox("Performance Rating", [1,2,3,4])
    JobInvolvement = st.slider("Job Involvement", 1, 4, 3)
    JobSatisfaction = st.slider("Job Satisfaction", 1, 4, 3)

with col3:
    BusinessTravel = st.selectbox("Business Travel",
                                  ["Travel_Rarely",
                                   "Travel_Frequently",
                                   "Non-Travel"])
    Department = st.selectbox("Department",
                              ["Sales",
                               "Research & Development",
                               "Human Resources"])
    EducationField = st.selectbox("Education Field",
                                  ["Life Sciences",
                                   "Medical",
                                   "Marketing",
                                   "Technical Degree",
                                   "Human Resources",
                                   "Other"])
    Gender = st.selectbox("Gender", ["Male", "Female"])
    JobRole = st.selectbox("Job Role",
                           ["Sales Executive",
                            "Research Scientist",
                            "Laboratory Technician",
                            "Manager",
                            "Sales Representative",
                            "Healthcare Representative",
                            "Manufacturing Director",
                            "Human Resources",
                            "Research Director"])
    MaritalStatus = st.selectbox("Marital Status",
                                 ["Single", "Married", "Divorced"])
    OverTime = st.selectbox("OverTime", ["Yes", "No"])

    EnvironmentSatisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
    RelationshipSatisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
    WorkLifeBalance = st.slider("Work Life Balance", 1, 4, 3)

# ================= PREDICTION ================= #

if st.button("Predict Attrition Risk"):

    input_data = pd.DataFrame([{
        'Age': Age,
        'BusinessTravel': BusinessTravel,
        'DailyRate': DailyRate,
        'Department': Department,
        'DistanceFromHome': DistanceFromHome,
        'Education': Education,
        'EducationField': EducationField,
        'EnvironmentSatisfaction': EnvironmentSatisfaction,
        'Gender': Gender,
        'HourlyRate': HourlyRate,
        'JobInvolvement': JobInvolvement,
        'JobLevel': JobLevel,
        'JobRole': JobRole,
        'JobSatisfaction': JobSatisfaction,
        'MaritalStatus': MaritalStatus,
        'MonthlyIncome': MonthlyIncome,
        'MonthlyRate': MonthlyRate,
        'NumCompaniesWorked': NumCompaniesWorked,
        'OverTime': OverTime,
        'PercentSalaryHike': PercentSalaryHike,
        'PerformanceRating': PerformanceRating,
        'RelationshipSatisfaction': RelationshipSatisfaction,
        'StockOptionLevel': StockOptionLevel,
        'TotalWorkingYears': TotalWorkingYears,
        'TrainingTimesLastYear': TrainingTimesLastYear,
        'WorkLifeBalance': WorkLifeBalance,
        'YearsAtCompany': YearsAtCompany,
        'YearsInCurrentRole': YearsInCurrentRole,
        'YearsSinceLastPromotion': YearsSinceLastPromotion,
        'YearsWithCurrManager': YearsWithCurrManager
    }])

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if probability > 0.7:
        st.error(f"🔴 High Attrition Risk ({probability*100:.2f}%)")
    elif probability > 0.4:
        st.warning(f"🟠 Moderate Attrition Risk ({probability*100:.2f}%)")
    else:  
        st.success(f"🟢 Low Attrition Risk ({probability*100:.2f}%)")

# ---------------- FOOTER ---------------- #
st.markdown("---")
st.markdown("Developed using Scikit-Learn, XGBoost & Streamlit")