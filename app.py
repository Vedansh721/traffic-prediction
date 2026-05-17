import streamlit as st
import numpy as np
import joblib

model = joblib.load('traffic_model.pkl')

st.set_page_config(page_title="Traffic Predictor", page_icon="🚦", layout="centered")

st.title("🚦 Traffic Prediction System")
st.markdown("Enter the details below to predict traffic conditions.")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    hour = st.slider("🕐 Hour of Day", 0, 23, 8)
    day_type = st.selectbox("📅 Day Type", ["Weekday", "Weekend"])

with col2:
    weather = st.selectbox("🌤️ Weather", ["Clear", "Rain", "Fog"])
    vehicle_count = st.number_input("🚗 Vehicle Count", min_value=10, max_value=500, value=150, step=10)

day_val = 0 if day_type == "Weekday" else 1
weather_val = ["Clear", "Rain", "Fog"].index(weather)

st.markdown("---")

if st.button("🔍 Predict Traffic", use_container_width=True):
    features = np.array([[hour, day_val, weather_val, vehicle_count]])
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]

    labels = {0: ("🟢 Low Traffic", "green"), 1: ("🟡 Medium Traffic", "orange"), 2: ("🔴 Heavy Traffic", "red")}
    label, color = labels[prediction]

    st.markdown(f"<h2 style='text-align:center; color:{color};'>{label}</h2>", unsafe_allow_html=True)

    st.markdown("#### Confidence Scores:")
    st.progress(float(proba[0]), text=f"Low: {proba[0]*100:.1f}%")
    st.progress(float(proba[1]), text=f"Medium: {proba[1]*100:.1f}%")
    st.progress(float(proba[2]), text=f"Heavy: {proba[2]*100:.1f}%")