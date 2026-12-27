
import gzip

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")

st.title("🩺 Diabetes Prediction App")
st.write("Machine Learning University Project")

st.warning("Educational use only. Not a medical diagnosis.")

@st.cache_resource
def load_models():
    lr = joblib.load("logistic_regression_model.joblib")
    with gzip.open("random_forest_model.joblib.gz", "rb") as f:
        rf = joblib.load(f)
    return lr, rf

lr_model, rf_model = load_models()

st.header("Enter Information")

gender = st.selectbox("Gender", ["Female", "Male", "Other"])
age = st.number_input("Age", 0, 100, 35)
hypertension = st.selectbox("Hypertension", [0, 1])
heart_disease = st.selectbox("Heart Disease", [0, 1])

smoking_history = st.selectbox(
    "Smoking History",
    ["never", "No Info", "current", "former", "ever", "not current"]
)

bmi = st.number_input("BMI", 0.0, 100.0, 25.0)
hba1c = st.number_input("HbA1c Level", 0.0, 20.0, 5.5)
glucose = st.number_input("Blood Glucose Level", 0, 500, 110)

choice = st.selectbox(
    "Choose Model",
    ["Random Forest", "Logistic Regression"]
)

if st.button("Predict"):
    data = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose
    }])

    
model = rf_model if choice == "Random Forest" else lr_model

result = model.predict(data)[0]

# Calculate diabetes probability
probability = model.predict_proba(data)[0][1] * 100

# Display prediction
if result == 1:
    st.error("Model prediction: Positive")
else:
    st.success("Model prediction: Negative")

# Display probability percentage
st.subheader("Diabetes Prediction Probability")

st.metric(
    label="Estimated Diabetes Probability",
    value=f"{probability:.2f}%"
)

st.progress(int(round(probability)))

st.caption("This is a model-estimated probability, not a medical diagnosis.")


    if result == 1:
        st.error("Model prediction: Positive")
    else:
        st.success("Model prediction: Negative")

    st.caption("This prediction is not a medical diagnosis.")
