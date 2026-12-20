#
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# -----------------------------------
# LOAD TRAINED MACHINE LEARNING MODEL
# -----------------------------------

MODEL_PATH = Path(__file__).parent / "student_performance_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.stop()

# -----------------------------------
# APPLICATION HEADER
# -----------------------------------

st.title("🎓 Student Performance Prediction System")

st.write(
    "Enter a student's academic information below "
    "to predict their expected final examination score."
)

st.divider()

# -----------------------------------
# STUDENT INFORMATION FORM
# -----------------------------------

with st.form("student_prediction_form"):

    st.subheader("Student Academic Information")

    study_hours = st.number_input(
        "Daily Study Hours",
        min_value=0.0,
        max_value=24.0,
        value=5.0,
        step=0.5
    )

    attendance = st.number_input(
        "Attendance Percentage",
        min_value=0.0,
        max_value=100.0,
        value=85.0,
        step=1.0
    )

    ai_hours = st.number_input(
        "Daily AI Usage Hours",
        min_value=0.0,
        max_value=24.0,
        value=2.0,
        step=0.5
    )

    ai_purpose = st.selectbox(
        "Primary AI Usage Purpose",
        [
            "Not Used",
            "Concept Understanding",
            "Summarization",
            "Direct Assignment Solving"
        ]
    )

    sleep_hours = st.number_input(
        "Nightly Sleep Hours",
        min_value=0.0,
        max_value=24.0,
        value=7.0,
        step=0.5
    )

    previous_gpa = st.number_input(
        "Previous GPA (out of 4.0)",
        min_value=0.0,
        max_value=4.0,
        value=3.2,
        step=0.1
    )

    submitted = st.form_submit_button(
        "Predict Student Performance",
        use_container_width=True
    )

# -----------------------------------
# MAKE PREDICTION
# -----------------------------------

if submitted:

    student_data = pd.DataFrame([{
        "Study_Hours_Per_Day": study_hours,
        "Attendance_Percentage": attendance,
        "AI_Tools_Usage_Hours": ai_hours,
        "AI_Usage_Purpose": ai_purpose,
        "Sleep_Hours_Per_Night": sleep_hours,
        "Previous_GPA": previous_gpa
    }])

    predicted_score = model.predict(student_data)[0]

    st.divider()

    st.subheader("Prediction Results")

    st.metric(
        label="Predicted Final Examination Score",
        value=f"{predicted_score:.2f} / 100"
    )

    st.progress(
        max(0.0, min(float(predicted_score) / 100, 1.0))
    )

    st.info(
        "This is a machine learning estimate, "
        "not a guaranteed examination result."
    )

    st.subheader("Student Information Summary")

    st.dataframe(
        student_data,
        use_container_width=True,
        hide_index=True
    )

    st.success("Prediction completed successfully!")
"""
Spyder Editor

This is a temporary script file.
"""

