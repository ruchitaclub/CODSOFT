import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("📩 Spam SMS Detection")

message = st.text_area("Enter SMS Message")

if st.button("Predict"):
    transformed_message = vectorizer.transform([message])

    prediction = model.predict(transformed_message)

    if prediction[0] == 1:
        st.error("🚨 Spam Message")
    else:
        st.success("✅ Ham Message")