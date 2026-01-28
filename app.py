import streamlit as st
import numpy as np
import joblib
import pandas as pd

# -----------------------------
# Load Model & Encoders
# -----------------------------
model = joblib.load("taxi_price_model.pkl")
encoders = joblib.load("encoders.pkl")

st.set_page_config(page_title="Taxi Price Prediction", page_icon="🚕")

st.title("🚕 Taxi Trip Price Prediction")
st.write("Predict taxi fare using Machine Learning")

df=pd.read_csv("data/taxi_trip_pricing.csv")
data=df.head(2)

st.text("sample:")
st.write(data)

# -----------------------------
# User Inputs
# -----------------------------
distance = st.number_input("Trip Distance (km)", min_value=0.00)
duration = st.number_input("Trip Duration (minutes)", min_value=1)
passengers = st.number_input("Passenger Count", min_value=1)

base_fare = st.number_input("Base Fare")
per_km_rate = st.number_input("Per Km Rate")
per_min_rate = st.number_input("Per Minute Rate")

time_of_day = st.selectbox("Time of Day", encoders["Time_of_Day"].classes_)
day_of_week = st.selectbox("Day of Week", encoders["Day_of_Week"].classes_)
traffic = st.selectbox("Traffic Conditions", encoders["Traffic_Conditions"].classes_)
weather = st.selectbox("Weather", encoders["Weather"].classes_)

# -----------------------------
# Encode Inputs
# -----------------------------
input_data = np.array([[ 
    distance,
    encoders["Time_of_Day"].transform([time_of_day])[0],
    encoders["Day_of_Week"].transform([day_of_week])[0],
    passengers,
    encoders["Traffic_Conditions"].transform([traffic])[0],
    encoders["Weather"].transform([weather])[0],
    base_fare,
    per_km_rate,
    per_min_rate,
    duration
]])

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Price"):
    prediction = model.predict(input_data)
    st.success(f"💰 Estimated Trip Price: ₹ {prediction[0]:.2f}")
