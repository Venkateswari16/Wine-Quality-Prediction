# Wine Quality Prediction App
import streamlit as st
import pandas as pd
import numpy as np
import pickle
from PIL import Image

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="🍷 Wine Quality Predictor",
    page_icon="🍇",
    layout="centered"
)

# ------------------------------
# App Title
# ------------------------------
st.markdown("<h1 style='text-align: center; color: purple;'>🍷 Wine Quality Prediction App 🍷</h1>", unsafe_allow_html=True)
st.markdown("---")

# ------------------------------
# Load the saved model & scaler
# ------------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("finalized_RFmodel.sav", "rb"))
    scaler = pickle.load(open("scaler_model.sav", "rb"))
    return model, scaler

model, scaler = load_model()

# ------------------------------
# Sidebar for user input
# ------------------------------
st.sidebar.header("Input Wine Features 🍇")

def user_input_features():
    fixed_acidity = st.sidebar.slider("Fixed Acidity", 4.0, 15.0, 7.4)
    volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.1, 1.5, 0.70)
    citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.00)
    residual_sugar = st.sidebar.slider("Residual Sugar", 0.2, 15.0, 0.64)
    chlorides = st.sidebar.slider("Chlorides", 0.01, 0.2, 0.09)
    free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 1, 72, 56)
    total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide", 6, 289, 98)
    density = st.sidebar.slider("Density", 0.990, 1.010, 1.0)
    pH = st.sidebar.slider("pH", 2.5, 4.5, 3.2)
    sulphates = st.sidebar.slider("Sulphates", 0.3, 2.0, 0.68)
    alcohol = st.sidebar.slider("Alcohol", 8.0, 15.0, 5.3)

    data = {
        "fixed acidity": fixed_acidity,
        "volatile acidity": volatile_acidity,
        "citric acid": citric_acid,
        "residual sugar": residual_sugar,
        "chlorides": chlorides,
        "free sulfur dioxide": free_sulfur_dioxide,
        "total sulfur dioxide": total_sulfur_dioxide,
        "density": density,
        "pH": pH,
        "sulphates": sulphates,
        "alcohol": alcohol
    }
    features = pd.DataFrame([data])
    return features

input_df = user_input_features()

# ------------------------------
# Predict Button
# ------------------------------
if st.button("🍷 Predict Wine Quality"):
    
    # Scale input
    input_scaled = scaler.transform(input_df)
    
    # Prediction
    prediction = model.predict(input_scaled)
    pred_quality = int(round(prediction[0]))
    
    # Display Results
    st.markdown("### 📝 Your Wine Prediction Result:")
    
    if pred_quality >= 7:
        st.markdown(f"<h2 style='text-align: center; color: green;'>🍷 Excellent Quality Wine! (Score: {pred_quality})</h2>", unsafe_allow_html=True)
    elif pred_quality >= 5:
        st.markdown(f"<h2 style='text-align: center; color: blue;'>🍷 Average Quality Wine (Score: {pred_quality})</h2>", unsafe_allow_html=True)
    else:
        st.markdown(f"<h2 style='text-align: center; color: red;'>🍷 Poor Quality Wine (Score: {pred_quality})</h2>", unsafe_allow_html=True)
    
    # Show user input features
    st.markdown("---")
    st.markdown("### 🍇 Input Wine Features")
    st.dataframe(input_df)

    # Optional: Add wine image
    try:
        image = Image.open("wine.jpg")  # Make sure you have wine.jpg in the same folder
        st.image(image, caption="Cheers! 🍷", use_column_width=True)
    except:
        pass
