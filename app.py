import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Food Waste Prediction App", page_icon="🍲")
st.title("🍲 Food Waste Prediction App")

data = pickle.load(open('knn_model.pkl', 'rb'))
model = data['model']
scaler = data['scaler']

food_type = st.selectbox("Food Type", ["Biryani", "Karahi", "Daal Sabzi", "Fast Food"])
quantity = st.slider("Quantity Prepared (kg)", 10, 200, 50)
guests = st.slider("Number of Guests", 20, 500, 100)
day = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
weather = st.selectbox("Weather", ["Sunny", "Rainy", "Cold"])
event = st.selectbox("Event Type", ["Wedding", "Office", "Home", "Restaurant"])

if st.button("Predict Waste"):
    food_map = {"Biryani": 0, "Karahi": 1, "Daal Sabzi": 2, "Fast Food": 3}
    day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    weather_map = {"Sunny": 0, "Rainy": 1, "Cold": 2}
    event_map = {"Wedding": 0, "Office": 1, "Home": 2, "Restaurant": 3}

    features = np.array([[food_map[food_type], quantity, guests, day_map[day], weather_map[weather], event_map[event]]])
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]

    st.success(f"Predicted Food Waste: {prediction:.2f} kg")
