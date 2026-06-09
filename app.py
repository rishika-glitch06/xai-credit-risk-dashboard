import streamlit as st
import joblib

st.set_page_config(page_title="German Credit Risk Explainability")

st.title("German Credit Risk Explainability Dashboard")

model = joblib.load("models/xgb_model.pkl")

st.success("Model Loaded Successfully")

st.write("Paper 1 Project - Explainable Credit Risk Prediction")
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="German Credit Risk Explainability")

st.title("German Credit Risk Explainability Dashboard")

model = joblib.load("models/xgb_model.pkl")

st.header("Customer Details")

age = st.slider("Age", 18, 75, 30)

job = st.selectbox(
    "Job",
    [0, 1, 2, 3]
)

credit_amount = st.number_input(
    "Credit Amount",
    min_value=250,
    max_value=20000,
    value=5000
)

duration = st.slider(
    "Duration (Months)",
    4,
    72,
    24
)

if st.button("Predict Risk"):

    st.success("Model Prediction Ready")

    st.write("Age:", age)
    st.write("Job:", job)
    st.write("Credit Amount:", credit_amount)
    st.write("Duration:", duration)