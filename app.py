import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Kredi Kartı Dolandırıcılık Tespiti", page_icon="💳", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_fraud_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_cols = joblib.load("feature_columns.pkl")
    return model, scaler, feature_cols

model, scaler, feature_cols = load_artifacts()

st.title("💳 Kredi Kartı Dolandırıcılık Tespit Sistemi")
st.write("En yüksek F1-Skoruna sahip **Decision Tree (Orijinal)** modeli ile anlık işlem riski analizi.")

with st.form("fraud_form"):
    col1, col2 = st.columns(2)
    with col1:
        amt = st.number_input("İşlem Tutarı ($)", min_value=0.0, value=150.0, step=10.0)
        hour = st.slider("İşlem Saati (0-23)", 0, 23, 14)
        age = st.number_input("Müşteri Yaşı", min_value=18, max_value=100, value=35)
    with col2:
        dist_km = st.number_input("Müşteri-İşyeri Mesafesi (km)", min_value=0.0, value=15.0, step=5.0)
        day_of_week = st.selectbox("Haftanın Günü (0=Pzt, 6=Paz)", list(range(7)), index=2)
        month = st.slider("Ay (1-12)", 1, 12, 6)

    category = st.selectbox(
        "İşyeri Kategorisi",
        ["grocery_pos", "shopping_net", "shopping_pos", "gas_transport", "entertainment", "food_dining", "misc_net", "misc_pos", "travel", "personal_care", "health_fitness", "home", "kids_pets"]
    )
    gender = st.selectbox("Cinsiyet", ["M", "F"])
    submitted = st.form_submit_button("İşlemi Analiz Et")

if submitted:
    # Tüm sütunları sıfırla oluştur
    input_dict = {col: 0 for col in feature_cols}
    if "amt" in input_dict: input_dict["amt"] = amt
    if "hour" in input_dict: input_dict["hour"] = hour
    if "age" in input_dict: input_dict["age"] = age
    if "dist_km" in input_dict: input_dict["dist_km"] = dist_km
    if "day_of_week" in input_dict: input_dict["day_of_week"] = day_of_week
    if "month" in input_dict: input_dict["month"] = month

    cat_col = f"category_{category}"
    if cat_col in input_dict: input_dict[cat_col] = 1
    if gender == "M" and "gender_M" in input_dict: input_dict["gender_M"] = 1

    input_df = pd.DataFrame([input_dict])[feature_cols]
    input_scaled = scaler.transform(input_df)

    pred = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1] * 100

    st.divider()
    if pred == 1:
        st.error(f"⚠️ **ŞÜPHELİ İŞLEM (Dolandırıcılık Riski: %{prob:.2f})**")
    else:
        st.success(f"✅ **GÜVENLİ İŞLEM (Dolandırıcılık Riski: %{prob:.2f})**")