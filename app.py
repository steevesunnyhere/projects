import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Telecom Churn Prediction",layout="centered")

st.title("Telecom Customer Churn Prediction")
st.write("Enter customer details to predict churn risk.")

# -----------------------------
# Load saved artifacts
# -----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("model_columns.pkl")
    return model, scaler, columns

model, scaler, model_columns = load_artifacts()

# -----------------------------
# Sidebar inputs
# -----------------------------
st.sidebar.header("Customer Details")

tenure = st.sidebar.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
monthly_charges = st.sidebar.number_input(
    "Monthly Charges", min_value=0.0, max_value=200.0, value=70.0
)
total_charges = st.sidebar.number_input(
    "Total Charges", min_value=0.0, max_value=10000.0, value=1500.0
)
senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1])

# -----------------------------
# Predict button
# -----------------------------
if st.button("Predict Churn"):
    # Create input dataframe
    input_data = pd.DataFrame({
        "senior_citizen": [senior_citizen],
        "tenure_months": [tenure],
        "monthly_charges": [monthly_charges],
        "total_charges": [total_charges]
    })

    # Add missing columns (for one-hot encoded features)
    for col in model_columns:
        if col not in input_data.columns:
            input_data[col] = 0

    # Ensure correct column order
    input_data = input_data[model_columns]

    # Scale numeric columns
    numeric_cols = [
        "senior_citizen",
        "tenure_months",
        "monthly_charges",
        "total_charges"
    ]
    input_data[numeric_cols] = scaler.transform(input_data[numeric_cols])

    # Prediction
    prediction = model.predict(input_data)[0]
    churn_prob = model.predict_proba(input_data)[0][1]

    # Display result
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"High Churn Risk — Probability: {churn_prob:.2%}")
    else:
        st.success(f"Low Churn Risk — Probability: {(1 - churn_prob):.2%}")

    # Confidence bar
    st.progress(int(churn_prob * 100))

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("Built with Streamlit | Model trained using Random Forest")