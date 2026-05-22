import streamlit as st
import numpy as np
import joblib

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("AI Diabetes Prediction System")

bmi = st.number_input("BMI", 10.0, 50.0, 22.0)

age = st.number_input("Age", 1, 100, 25)

if st.button("Predict"):

    data = np.array([[bmi, age]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("Diabetic")
    else:
        st.success("Non-Diabetic")