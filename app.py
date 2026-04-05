import streamlit as st
import joblib
import pandas as pd
import numpy as np

# 1. Load Model dan Daftar Fitur
model = joblib.load('model_life_expectancy.pkl')
features = joblib.load('model_features.pkl')

st.set_page_config(page_title="Prediksi Angka Harapan Hidup", layout="centered")

# UI Header
st.title("🌍 Prediksi Angka Harapan Hidup")
st.write("Masukkan data kesehatan dan ekonomi untuk mendapatkan estimasi.")

# 2. Membuat Form Input Otomatis berdasarkan Fitur
st.sidebar.header("Input Parameter")
input_data = {}

for col in features:
    # Jika fiturnya adalah 'Gender', buat dropdown
    if col == 'Gender':
        val = st.sidebar.selectbox("Gender", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
    else:
        # Untuk angka, buat inputan manual
        val = st.sidebar.number_input(f"Masukkan {col}", value=0.0)
    input_data[col] = val

# 3. Tombol Prediksi
if st.button("Hitung Estimasi"):
    # Ubah input ke DataFrame
    df_input = pd.DataFrame([input_data])
    
    # Pastikan urutan kolom sesuai dengan saat training
    df_input = df_input[features]
    
    # Lakukan Prediksi
    prediction = model.predict(df_input)
    
    # Tampilkan Hasil
    st.success(f"### Estimasi Angka Harapan Hidup: {prediction[0]:.2f} Tahun")
    
    # Dekorasi Tambahan
    st.info("Hasil ini didasarkan pada model regresi yang telah dilatih.")