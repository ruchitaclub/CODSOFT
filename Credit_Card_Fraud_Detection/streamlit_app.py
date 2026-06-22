import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load("model.pkl")

st.title("💳 Credit Card Fraud Detection")

st.write("Enter transaction details:")

# Create 30 inputs (Time + V1-V28 + Amount)
features = []

features.append(st.number_input("Time"))

for i in range(1, 29):
    features.append(st.number_input(f"V{i}"))

features.append(st.number_input("Amount"))

if st.button("Predict"):
    data = pd.DataFrame([features])

    prediction = model.predict(data)

    if prediction[0] == 0:
        st.success("✅ Legitimate Transaction")
    else:
        st.error("🚨 Fraudulent Transaction")