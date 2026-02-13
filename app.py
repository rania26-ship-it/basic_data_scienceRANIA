import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

st.set_page_config(layout="centered")
st.title('Aplikasi Prediksi Gaji Awal Lulusan Pelatihan Vokasi')

# --- 1. Fungsi untuk Memuat Model, Scaler, dan Encoders ---
@st.cache_resource
def load_artifacts():
    # Inisialisasi semua variabel artefak ke None
    model = None
    scaler = None
    le_pendidikan = None
    le_jurusan = None
    feature_cols = None

    try:
        # Memuat model terbaik (sesuai nama file yang benar)
        with open('best_regression_model.pkl', 'rb') as file:
            model = pickle.load(file)

        # Memuat scaler
        with open('scaler.pkl', 'rb') as file:
            scaler = pickle.load(file)

        # Memuat LabelEncoders
        with open('le_pendidikan.pkl', 'rb') as file:
            le_pendidikan = pickle.load(file)
        with open('le_jurusan.pkl', 'rb') as file:
            le_jurusan = pickle.load(file)

        # Memuat daftar nama kolom fitur
        with open('feature_cols.pkl', 'rb') as file:
            feature_cols = pickle.load(file)

        return model, scaler, le_pendidikan, le_jurusan, feature_cols

    except Exception as e: # Tangkap semua jenis exception saat memuat
        print(f"Error loading artifacts: {e}") # Log kesalahan untuk debugging
        return None, None, None, None, None # Kembalikan None untuk semua jika ada kesalahan

# Memuat semua artefak yang diperlukan
model, scaler, le_pendidikan, le_jurusan, feature_cols = load_artifacts()

# --- Penanganan Kesalahan Pemuatan Artefak di luar fungsi load_artifacts() ---
if model is None or scaler is None or le_pendidikan is None or le_jurusan is None or feature_cols is None:
    st.error("Terjadi kesalahan saat memuat model atau preprocessor. Pastikan semua file artefak (.pkl) ada di direktori yang sama dan tidak korup.")
    st.stop() # Hentikan aplikasi jika komponen esensial tidak berhasil dimuat

# Mendefinisikan pemetaan gender (sesuai dengan notebook)
mapping_gender = {'Pria':'Laki-laki', 'L':'Laki-laki', 'P': 'Wanita'}

# Mendefinisikan daftar kolom one-hot encoded (berdasarkan feature_cols)
one_hot_cols_from_X_train = [col for col in feature_cols if col.startswith('Jenis_Kelamin_') or col.startswith('Status_Bekerja_')]

# --- 2. Bidang Input untuk Antarmuka Pengguna Streamlit ---
st.header('Masukkan Data Peserta')

usia = st.slider('Usia', 18, 60, 30)
durasi_jam = st.slider('Durasi Pelatihan (Jam)', 20, 100, 60)
nilai_ujian = st.slider('Nilai Ujian', 50.0, 100.0, 75.0, step=0.1) # Menambahkan step untuk presisi

# Mengambil opsi dari LabelEncoders yang dimuat
pendidikan_options = sorted(le_pendidikan.classes_.tolist()) if le_pendidikan is not None else ['SMA', 'SMK', 'D3', 'S1', 'S2']
pendidikan = st.selectbox('Pendidikan Terakhir', pendidikan_options)

jurusan_options = sorted(le_jurusan.classes_.tolist()) if le_jurusan is not None else ['Otomotif', 'Desain Grafis', 'Teknik Las', 'Teknik Listrik', 'Administrasi']
jurusan = st.selectbox('Jurusan Pelatihan', jurusan_options)

jenis_kelamin_options = ['Laki-laki', 'Wanita']
jenis_kelamin = st.radio('Jenis Kelamin', jenis_kelamin_options)

status_bekerja_options = ['Belum Bekerja', 'Sudah Bekerja']
status_bekerja = st.radio('Status Bekerja', status_bekerja_options)


# --- 3. Fungsi Preprocessing (Mereplikasi langkah preprocessing dari notebook) ---
def preprocess_input(usia, durasi_jam, nilai_ujian, pendidikan, jurusan, jenis_kelamin, status_bekerja,
                     le_pendidikan, le_jurusan, scaler, feature_cols, mapping_gender, one_hot_cols_from_X_train):

    # Membuat DataFrame dari data input
    input_data = pd.DataFrame({
        'Usia': [usia],
        'Durasi_Jam': [durasi_jam],
        'Nilai_Ujian': [nilai_ujian],
        'Pendidikan': [pendidikan],
        'Jurusan': [jurusan],
        'Jenis_Kelamin': [jenis_kelamin],
        'Status_Bekerja': [status_bekerja]
    })

    df_processed = input_data.copy()

    # Menerapkan pemetaan gender
    df_processed['Jenis_Kelamin'] = df_processed['Jenis_Kelamin'].replace(mapping_gender)

    # Menerapkan Label Encoding
    try:
        df_processed['Pendidikan'] = le_pendidikan.transform(df_processed['Pendidikan'])
        df_processed['Jurusan'] = le_jurusan.transform(df_processed['Jurusan'])
    except ValueError as e:
        st.error(f"Error saat Label Encoding: {e}. Pastikan kategori yang dipilih valid.")
        st.stop() # Hentikan eksekusi jika encoding gagal

    # Menerapkan One-Hot Encoding
    list_cols_to_onehot = ['Jenis_Kelamin', 'Status_Bekerja']
    df_onehot = pd.get_dummies(df_processed[list_cols_to_onehot], prefix=list_cols_to_onehot)
    df_onehot = df_onehot.astype(int) # Konversi boolean ke integer 0/1

    # Menyelaraskan kolom one-hot encoded dengan kolom data latih (feature_cols)
    # Membuat DataFrame dengan semua kolom one-hot yang diharapkan dan mengisi dengan 0
    df_onehot_aligned = pd.DataFrame(0, index=df_onehot.index, columns=one_hot_cols_from_X_train)
    # Mengisi nilai untuk kolom yang ada
    for col in df_onehot.columns:
        if col in df_onehot_aligned.columns:
            df_onehot_aligned[col] = df_onehot[col]

    # Menghilangkan kolom kategorikal asli yang sudah di-one-hot encode dan menggabungkan hasilnya
    df_processed.drop(columns=list_cols_to_onehot, inplace=True)
    df_final_features = pd.concat([
        df_processed[['Usia', 'Durasi_Jam', 'Nilai_Ujian', 'Pendidikan', 'Jurusan']], # Numerik & Label Encoded
        df_onehot_aligned # One-Hot Encoded
    ], axis=1)

    # Mengurutkan ulang kolom agar sama persis dengan urutan fitur data latih sebelum scaling
    df_final_features = df_final_features[feature_cols]

    # Menerapkan Standard Scaling
    scaled_features = scaler.transform(df_final_features)
    df_scaled_features = pd.DataFrame(scaled_features, columns=feature_cols) # Konversi kembali ke DataFrame

    return df_scaled_features

# --- 4. Tombol Prediksi dan Menampilkan Hasil ---
if st.button('Prediksi Gaji Awal'):
    processed_input = preprocess_input(usia, durasi_jam, nilai_ujian, pendidikan, jurusan,
                                       jenis_kelamin, status_bekerja,
                                       le_pendidikan, le_jurusan, scaler, feature_cols,
                                       mapping_gender, one_hot_cols_from_X_train)

    prediction = model.predict(processed_input)

    st.success(f'Prediksi Gaji Awal: Rp {prediction[0] * 1_000_000:,.2f}')
    st.info(f"Ini setara dengan **{prediction[0]:.2f} Juta Rupiah**.")

st.subheader('Catatan:')
st.markdown("""
*   Gaji diprediksi dalam Juta Rupiah.
*   Model ini menggunakan data yang telah dibersihkan dan diolah.
""")
