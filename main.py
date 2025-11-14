# main.py
import streamlit as st
import joblib
import re
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


# --- 1. Load Model ---
@st.cache_resource
def load_model():
    return joblib.load(r"C:\Users\91964\Documents\PROJECTS\Product Review Sentiment Analyzer\logistic_reg.pkl")

model = load_model()


# --- 2. Define Cleaning Function ---
def clean_data(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# --- 3. Check if Model is Fitted ---
try:
    check_is_fitted(model)
except NotFittedError:
    st.error("⚠️ Model not trained yet. Please retrain using train_model.py first.")
    st.stop()


# --- 4. Streamlit UI ---
st.title("Product Sentiment Analyzer")

user_input = st.text_area("🗣️ Enter a product review:", placeholder="Type your feedback here...")


# --- 5. Prediction ---
if st.button("Predict Sentiment"):
    if user_input.strip():
        clean_text = clean_data(user_input)
        prediction = model.predict([clean_text])[0]

        # Optional: add emoji feedback
        if prediction.lower() == "positive":
            emoji = "😊"
        elif prediction.lower() == "negative":
            emoji = "😡"
        else:
            emoji = "😐"

        st.success(f"💬 Predicted Sentiment: **{prediction.upper()}** {emoji}")
    else:
        st.warning("Please enter a review to analyze.")
