import streamlit as st
import joblib

# Load saved files
model = joblib.load("model.pkl")
tfidf = joblib.load("tfidf.pkl")

# Title
st.title("🎬 Movie Genre Classification")

# User input
movie_description = st.text_area(
    "Enter Movie Description:"
)

# Predict button
if st.button("Predict Genre"):
    if movie_description:
        vector = tfidf.transform([movie_description])
        prediction = model.predict(vector)

        st.success(f"Predicted Genre: {prediction[0]}")
    else:
        st.warning("Please enter a movie description.")