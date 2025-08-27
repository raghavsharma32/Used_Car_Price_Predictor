import streamlit as st
import numpy as np
import pandas as pd
import pickle
import gzip
import os

# ========== PART 1: Reconstruct Model from Compressed Parts ==========

def decompress_two_parts_to_file(input_part1_path, input_part2_path, output_file_path):
    with open(input_part1_path, 'rb') as f_in1:
        compressed_part1 = f_in1.read()
    with open(input_part2_path, 'rb') as f_in2:
        compressed_part2 = f_in2.read()

    decompressed_part1 = gzip.decompress(compressed_part1)
    decompressed_part2 = gzip.decompress(compressed_part2)

    combined_data = decompressed_part1 + decompressed_part2

    with open(output_file_path, 'wb') as f_out:
        f_out.write(combined_data)

# Paths
PART1 = "/Users/raghavsharma/Desktop/used-cars-price-prediction/model/model_part1.gz"
PART2 = "/Users/raghavsharma/Desktop/used-cars-price-prediction/model/model_part2.gz"
MODEL_PATH = "/Users/raghavsharma/Desktop/used-cars-price-prediction/model/model.pkl"

# Rebuild the model file if not already present
if not os.path.exists(MODEL_PATH):
    decompress_two_parts_to_file(PART1, PART2, MODEL_PATH)

# ========== PART 2: Load the Model ==========
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

# ========== PART 3: Streamlit UI ==========
st.set_page_config(page_title="Used Car Price Predictor", layout="centered")
st.title("🚗 Used Car Price Prediction")
st.markdown("Enter the car details below to estimate its **selling price**.")

# Sidebar or main UI form for input
with st.form("car_form"):
    col1, col2 = st.columns(2)

    with col1:
        vehicle_age = st.slider("Vehicle Age (in years)", 0, 30, 5)
        km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=1000000, value=30000, step=1000)
        mileage = st.number_input("Mileage (km/l)", min_value=0.0, max_value=40.0, value=18.0)
        engine = st.number_input("Engine (CC)", min_value=500, max_value=5000, value=1197)

    with col2:
        max_power = st.number_input("Max Power (bhp)", min_value=20.0, max_value=500.0, value=80.0)
        seats = st.selectbox("Seats", options=[2, 4, 5, 6, 7, 8], index=2)
        seller_type = st.selectbox("Seller Type", options=["Dealer", "Individual", "Trustmark Dealer"])
        fuel_type = st.selectbox("Fuel Type", options=["CNG", "Diesel", "Electric", "LPG", "Petrol"])
        transmission_type = st.selectbox("Transmission Type", options=["Manual", "Automatic"])

    submitted = st.form_submit_button("Predict Price 💰")

# ========== PART 4: Inference ==========
if submitted:
    # Create empty input features with all dummy columns
    input_dict = {
        "vehicle_age": vehicle_age,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
        "seller_type_Dealer": 0,
        "seller_type_Individual": 0,
        "seller_type_Trustmark Dealer": 0,
        "fuel_type_CNG": 0,
        "fuel_type_Diesel": 0,
        "fuel_type_Electric": 0,
        "fuel_type_LPG": 0,
        "fuel_type_Petrol": 0,
        "transmission_type_Automatic": 0,
        "transmission_type_Manual": 0
    }

    # Set correct one-hot encoded columns
    input_dict[f"seller_type_{seller_type}"] = 1
    input_dict[f"fuel_type_{fuel_type}"] = 1
    input_dict[f"transmission_type_{transmission_type}"] = 1

    input_df = pd.DataFrame([input_dict])

    # Prediction
    prediction = model.predict(input_df)[0]
    formatted_price = f"₹ {int(prediction):,}"

    st.success(f"**Estimated Selling Price:** {formatted_price}")
