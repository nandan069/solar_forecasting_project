import streamlit as st
import pandas as pd
import numpy as np
import pickle
from xgboost import XGBRegressor
import folium
from folium.plugins import MarkerCluster
import streamlit.components.v1 as components

# Load model
@st.cache_resource
def load_model():
    with open("models/xgb_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

st.set_page_config(layout="wide")
st.title("🔆 Solar Energy Forecasting App")
st.markdown("Upload your solar data to get predictions and visualize solar energy output across locations.")

uploaded_file = st.file_uploader("📤 Upload Solar Dataset (CSV)", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file, parse_dates=['DATE_TIME'])
    df.fillna(method='ffill', inplace=True)

    # Feature Engineering
    df['hour'] = df['DATE_TIME'].dt.hour
    df['day'] = df['DATE_TIME'].dt.day
    df['month'] = df['DATE_TIME'].dt.month

    X = df[['GHI', 'Temperature', 'WindSpeed', 'hour', 'day', 'month']]
    predictions = model.predict(X)
    df['Predicted_SolarPower'] = predictions

    st.success("✅ Prediction Complete!")
    st.dataframe(df[['DATE_TIME', 'Predicted_SolarPower']])

    st.line_chart(df.set_index('DATE_TIME')['Predicted_SolarPower'])

    # Map Display
    st.subheader("🗺️ Map: Predicted Solar Energy at Key Locations")

    # Predefined sample locations (you can expand these)
    locations = [(28.61, 77.20, "Delhi"), (19.07, 72.87, "Mumbai"), (13.08, 80.27, "Chennai"), (22.57, 88.36, "Kolkata")]

    solar_map = folium.Map(location=[22.5, 78.9], zoom_start=5)
    marker_cluster = MarkerCluster().add_to(solar_map)

    for lat, lon, city in locations:
        sample_input = np.array([[500, 30, 3, 12, 5, 5]])  # mock input, you can replace with real
        predicted = model.predict(sample_input)[0]
        popup_text = f"{city} - Predicted Solar Power: {round(predicted, 2)} kW"
        folium.Marker(location=[lat, lon], popup=popup_text).add_to(marker_cluster)

    solar_map.save("app/solar_map.html")

    with open("app/solar_map.html", 'r', encoding='utf-8') as f:
        map_html = f.read()
        components.html(map_html, height=500)

else:
    st.info("📎 Please upload a CSV file with solar data to begin.")

