import os
import gradio as gr
import pandas as pd
import joblib

# Load existing trained model
model = joblib.load("logistic_regression_model.joblib")


def predict_diabetes(
    gender,
    age,
    hypertension,
    heart_disease,
    smoking_history,
    bmi,
    hba1c,
    glucose
):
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

    result = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1] * 100

    if result == 1:
        prediction = "Positive"
    else:
        prediction = "Negative"

    return prediction, round(float(probability), 2)


with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# 🩺 Diabetes Prediction System")
    gr.Markdown("Machine Learning University Project")
    gr.Markdown(
        "Educational use only. This tool is not a medical diagnosis."
    )

    with gr.Row():
        with gr.Column():
            gender = gr.Dropdown(
                ["Female", "Male", "Other"],
                label="Gender",
                value="Male"
            )

            age = gr.Slider(
                0, 100, value=35, step=1,
                label="Age"
            )

            hypertension = gr.Radio(
                [0, 1], label="Hypertension", value=0
            )

            heart_disease = gr.Radio(
                [0, 1], label="Heart Disease", value=0
            )

        with gr.Column():
            smoking_history = gr.Dropdown(
                ["never", "No Info", "current",
                 "former", "ever", "not current"],
                label="Smoking History",
                value="never"
            )

            bmi = gr.Slider(
                0, 100, value=25, step=0.1,
                label="BMI"
            )

            hba1c = gr.Slider(
                0, 20, value=5.5, step=0.1,
                label="HbA1c Level"
            )

            glucose = gr.Slider(
                0, 500, value=110, step=1,
                label="Blood Glucose Level"
            )

    predict_btn = gr.Button(
        "Predict Diabetes", variant="primary"
    )

    prediction = gr.Textbox(label="Prediction Result")
    probability = gr.Number(label="Estimated Probability (%)")

    predict_btn.click(
        fn=predict_diabetes,
        inputs=[
            gender, age, hypertension, heart_disease,
            smoking_history, bmi, hba1c, glucose
        ],
        outputs=[prediction, probability]
    )

port = int(os.environ.get("PORT", 10000))

demo.launch(
    server_name="0.0.0.0",
    server_port=port
)
