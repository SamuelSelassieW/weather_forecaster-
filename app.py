import streamlit as st
import pandas as pd
import joblib
import base64
from advanced_weather_model import load_and_preprocess_data, encode_features

# ============================
# Custom Background & Styling
# ============================
def set_background(image_file):
    try:
        with open(image_file, "rb") as f:
            data = f.read()
        encoded = base64.b64encode(data).decode()
        page_bg = f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            color: white !important;
        }}
        h1, h2, h3, h4, h5, h6, p, label {{
            color: white !important;
            text-shadow: 1px 1px 2px black;
        }}
        .stButton>button {{
            background-color: #007BFF;
            color: white !important;
            border-radius: 10px;
        }}
        </style>
        """
        st.markdown(page_bg, unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("Background image not found. Using default theme.")

# Set background (optional)
set_background("clouds.jpg")

# ============================
# Load Model & Components
# ============================
try:
    model = joblib.load("advanced_weather_prediction_model.pkl")
    encoder = joblib.load("label_encoder.pkl")
    selector = joblib.load("feature_selector.pkl")
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

st.title("Your Preferred Weather Prediction App")
st.write("Upload a dataset or enter values manually to predict weather type.")

# ============================
# Helper: Season Mapping
# ============================
def month_to_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Autumn'

# Ensure consistent dummy columns (all 4 seasons)
def ensure_season_columns(df):
    expected_cols = ["Season_Autumn", "Season_Spring", "Season_Summer", "Season_Winter"]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0
    return df

# ============================
# Option 1: File Upload
# ============================
uploaded_file = st.file_uploader("Upload a CSV file (with weather features)", type=["csv"])

if uploaded_file is not None:
    try:
        input_data = pd.read_csv(uploaded_file)
        st.success("File uploaded successfully. Preview below:")
        st.dataframe(input_data.head())

        if st.button("Predict from CSV"):
            processed_data = load_and_preprocess_data(input_data)
            processed_data, _ = encode_features(processed_data)

            processed_data = processed_data.drop("Weather", axis=1, errors="ignore")
            processed_data = ensure_season_columns(processed_data)

            X_selected = selector.transform(processed_data)
            predictions = model.predict(X_selected)
            predicted_labels = encoder.inverse_transform(predictions)

            input_data["Predicted_Weather"] = predicted_labels
            st.success("Predictions completed!")
            st.dataframe(input_data)

            csv = input_data.to_csv(index=False).encode("utf-8")
            st.download_button("Download Predictions as CSV", data=csv,
                               file_name="weather_predictions.csv", mime="text/csv")

    except Exception as e:
        st.error(f"Error processing file: {e}")

else:
    st.info("ℹ No file uploaded. Please enter weather conditions manually below.")

    # ============================
    # Option 2: Manual Input
    # ============================
    st.subheader("Manual Input")

    temp = st.number_input("Temperature (°C)", value=20.0)
    dew_point = st.number_input("Dew Point (°C)", value=10.0)
    humidity = st.number_input("Relative Humidity (%)", value=60.0)
    wind_speed = st.number_input("Wind Speed (km/h)", value=10.0)
    visibility = st.number_input("Visibility (km)", value=20.0)
    pressure = st.number_input("Pressure (kPa)", value=101.0)
    day = st.number_input("Day of Month", min_value=1, max_value=31, value=15)
    month = st.number_input("Month", min_value=1, max_value=12, value=6)

    season = month_to_season(month)

    if st.button("Predict Weather (Manual Input)"):
        input_data = pd.DataFrame([{
            'Temp_C': temp,
            'Dew Point Temp_C': dew_point,
            'Rel Hum_%': humidity,
            'Wind Speed_km/h': wind_speed,
            'Visibility_km': visibility,
            'Press_kPa': pressure,
            'Day': day,
            'Month': month,
            'Season': season
        }])

        processed_data = load_and_preprocess_data(input_data)
        processed_data, _ = encode_features(processed_data)

        processed_data = processed_data.drop("Weather", axis=1, errors="ignore")
        processed_data = ensure_season_columns(processed_data)

        try:
            X_selected = selector.transform(processed_data)
            prediction = model.predict(X_selected)
            predicted_label = encoder.inverse_transform(prediction)
            st.success(f"Predicted Weather: **{predicted_label[0]}**")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
