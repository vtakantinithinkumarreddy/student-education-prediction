# =========================================================
# STUDENT PERFORMANCE PREDICTION PROJECT
# ML + UI (Phase-wise in a Single Python File)
# =========================================================


# ======================= PHASE 1 =========================
# PROJECT SETUP & DATA UNDERSTANDING
# =========================================================

import pandas as pd
from sklearn.model_selection import train_test_split

print("\n================ PHASE 1: DATA UNDERSTANDING ================\n")

DATA_PATH = "StudentPerformanceFactors.csv"
data = pd.read_csv(DATA_PATH)

print("First 5 rows of the dataset:")
print(data.head())

print("\nDataset Shape (Rows, Columns):")
print(data.shape)

print("\nDataset Information:")
print(data.info())

print("\nMissing Values in Each Column:")
print(data.isnull().sum())

print("\nDataset Columns:")
print(data.columns)

TARGET_COLUMN = "Exam_Score"
print(f"\nTarget Variable Identified: {TARGET_COLUMN}")

print("\nPHASE 1 COMPLETED SUCCESSFULLY!")


# ======================= PHASE 2 =========================
# DATA PREPROCESSING
# =========================================================

print("\n================ PHASE 2: DATA PREPROCESSING ================\n")

X = data.drop("Exam_Score", axis=1)
y = data["Exam_Score"]

categorical_columns = X.select_dtypes(include=["object"]).columns
print("Categorical Columns:", categorical_columns)

X_encoded = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

print("Training size:", X_train.shape)
print("Testing size:", X_test.shape)

print("\nPHASE 2 COMPLETED SUCCESSFULLY!")


# ======================= PHASE 3 =========================
# MODEL TRAINING & EVALUATION
# =========================================================

print("\n================ PHASE 3: MODEL TRAINING ================\n")

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.2f}")

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(X_encoded.columns, open("features.pkl", "wb"))

print("\nModel and feature columns saved.")
print("\nPHASE 3 COMPLETED SUCCESSFULLY!")

# ======================= PHASE 4 =========================
# STREAMLIT UI & MODEL INTEGRATION (DARK MODE + VALIDATION)
# =========================================================

import streamlit as st
import numpy as np

st.set_page_config(
    page_title="Student Performance Prediction",
    layout="wide",
    page_icon="🎓"
)

# ---------- DARK MODE CSS ----------
st.markdown("""
<style>
.stApp {
    background-color: #1E1E1E;
    color: white;
}

h1, h2, h3, h4, h5, h6, label {
    color: white !important;
}

input {
    background-color: #2C2C2C !important;
    color: white !important;
    border-radius: 8px !important;
}

.stButton > button {
    background-color: #4A90E2;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.title("🎓 Student Performance Prediction System")
st.caption("Using Academic, Environmental & Behavioral Factors")

# ---------- LOAD MODEL ----------
model = pickle.load(open("model.pkl", "rb"))
feature_columns = pickle.load(open("features.pkl", "rb"))

# ---------- SAFE INPUT FUNCTION ----------
def safe_int_input(label, default):
    value = st.text_input(label, default)
    try:
        return int(value)
    except:
        st.error(f"❌ Invalid datatype in '{label}'. Please enter numbers only.")
        st.stop()

# ---------- TWO-COLUMN LAYOUT ----------
col1, col2 = st.columns(2)

# -------- Academic Inputs (Manual Entry) --------
with col1:
    st.subheader("📚 Academic Details")

    hours_studied = safe_int_input("Hours Studied", "5")
    attendance = safe_int_input("Attendance (%)", "75")
    previous_scores = safe_int_input("Previous Scores", "60")
    sleep_hours = safe_int_input("Sleep Hours", "7")
    motivation = safe_int_input("Motivation Level (1–10)", "5")
    tutoring_sessions = safe_int_input("Tutoring Sessions", "1")

# -------- Environment Inputs --------
with col2:
    st.subheader("🏫 Environment Factors")

    parental_involvement = st.selectbox("Parental Involvement", ["Low", "Medium", "High"])
    access_resources = st.selectbox("Access to Resources", ["Low", "Medium", "High"])
    internet_access = st.selectbox("Internet Access", ["Yes", "No"])
    extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
    teacher_quality = st.selectbox("Teacher Quality", ["Low", "Medium", "High"])
    peer_influence = st.selectbox("Peer Influence", ["Positive", "Neutral", "Negative"])

st.divider()

# ---------- PREDICTION ----------
if st.button("🚀 Predict Performance"):

    input_data = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns
    )

    # Numeric Features
    input_data["Hours_Studied"] = hours_studied
    input_data["Attendance"] = attendance
    input_data["Previous_Scores"] = previous_scores
    input_data["Sleep_Hours"] = sleep_hours
    input_data["Motivation_Level"] = motivation
    input_data["Tutoring_Sessions"] = tutoring_sessions

    # Categorical Encoding
    def set_category(prefix, value):
        col = f"{prefix}_{value}"
        if col in input_data.columns:
            input_data[col] = 1

    set_category("Parental_Involvement", parental_involvement)
    set_category("Access_to_Resources", access_resources)
    set_category("Internet_Access", internet_access)
    set_category("Extracurricular_Activities", extracurricular)
    set_category("Teacher_Quality", teacher_quality)
    set_category("Peer_Influence", peer_influence)

    input_data = input_data[feature_columns]

    predicted_score = model.predict(input_data)[0]

    st.subheader("📊 Prediction Result")

    if predicted_score >= 75:
        st.success(f"✅ Good Performance — Score: {int(predicted_score)}")
    elif predicted_score >= 60:
        st.info(f"⚠️ Average Performance — Score: {int(predicted_score)}")
    else:
        st.error(f"❌ Needs Improvement — Score: {int(predicted_score)}")
