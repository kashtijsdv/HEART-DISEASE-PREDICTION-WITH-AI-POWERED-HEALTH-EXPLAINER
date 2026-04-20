import streamlit as st
import pandas as pd
import joblib
import requests

# Load model, scaler, and columns
model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load('columns.pkl')

# OpenRouter API config
OPENROUTER_API_KEY = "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"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

def get_ai_health_explanation(patient_data: dict, prediction: int) -> str:
    """Call OpenRouter API to get an AI-generated health explanation."""
    
    risk_level = "HIGH RISK of heart disease" if prediction == 1 else "LOW RISK of heart disease"
    
    prompt = f"""You are a friendly and empathetic health assistant. A patient has just received a heart disease risk assessment from a KNN machine learning model.

Prediction Result: {risk_level}

Patient Details:
- Age: {patient_data['age']}, Sex: {patient_data['sex']}
- Chest Pain Type: {patient_data['chest_pain']}
- Resting Blood Pressure: {patient_data['resting_bp']} mm Hg
- Cholesterol: {patient_data['cholesterol']} mg/dL
- Fasting Blood Sugar > 120 mg/dL: {"Yes" if patient_data['fasting_bs'] == 1 else "No"}
- Resting ECG: {patient_data['resting_ecg']}
- Max Heart Rate: {patient_data['max_hr']} bpm
- Exercise-Induced Angina: {patient_data['exercise_angina']}
- Oldpeak (ST Depression): {patient_data['oldpeak']}
- ST Slope: {patient_data['st_slope']}

Please provide a response in the following 3 sections:

**1. What This Result Means**
Explain the prediction result in simple, easy-to-understand language (2-3 sentences). Avoid medical jargon.

**2. Key Risk Factors to Watch**
Based on the patient's specific values, highlight 2-3 values that are most significant (either concerning or reassuring), and explain why in plain language.

**3. Personalized Lifestyle Advice**
Give 3-4 specific, actionable lifestyle tips tailored to this patient's profile to help improve or maintain heart health.

End with a short disclaimer that this is an AI-based assessment and the patient should consult a doctor for professional medical advice.
"""

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://heart-disease-predictor.streamlit.app",
        "X-Title": "Heart Disease Predictor"
    }

    payload = {
        "model": "anthropic/claude-3-haiku",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": 700,
        "temperature": 0.7
    }

    try:
        response = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except requests.exceptions.Timeout:
        return "⚠️ AI explanation timed out. Please try again."
    except requests.exceptions.RequestException as e:
        return f"⚠️ Could not fetch AI explanation: {str(e)}"
    except (KeyError, IndexError):
        return "⚠️ Unexpected response from AI service. Please try again."


# ─── Streamlit UI ───────────────────────────────────────────────────────────

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")

st.title('❤️ Heart Disease Prediction')
st.markdown('**by Kshitij** — This app predicts the likelihood of heart disease based on your health data.')

st.divider()

# Input fields
col1, col2 = st.columns(2)

with col1:
    age = st.slider('Age', 18, 100, 40)
    sex = st.selectbox('Sex', ['Male', 'Female'])
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])

with col2:
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.slider("Max Heart Rate", 60, 220, 150)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
    oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

st.divider()

if st.button("🔍 Predict & Get AI Explanation", use_container_width=True, type="primary"):

    # ── Build input for model ──
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    # ── Show prediction result ──
    st.subheader("📊 Prediction Result")
    if prediction == 1:
        st.error("⚠️ **High Risk of Heart Disease** — Please consult a cardiologist.")
    else:
        st.success("✅ **Low Risk of Heart Disease** — Keep up the healthy habits!")

    # ── AI Health Explanation ──
    st.subheader("🤖 AI Health Explainer")

    with st.spinner("Analyzing your health data with AI..."):
        patient_data = {
            "age": age,
            "sex": sex,
            "chest_pain": chest_pain,
            "resting_bp": resting_bp,
            "cholesterol": cholesterol,
            "fasting_bs": fasting_bs,
            "resting_ecg": resting_ecg,
            "max_hr": max_hr,
            "exercise_angina": exercise_angina,
            "oldpeak": oldpeak,
            "st_slope": st_slope
        }
        explanation = get_ai_health_explanation(patient_data, prediction)

    st.markdown(explanation)