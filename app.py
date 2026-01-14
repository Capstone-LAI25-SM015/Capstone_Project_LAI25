import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image, UnidentifiedImageError
import pickle

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide" # Menggunakan mode lebar untuk fleksibilitas layout
)

# --- CUSTOM CSS UNTUK TAMPILAN MENARIK ---
st.markdown("""
    <style>
    /* Background utama */
    .stApp {
        background: url("https://images.unsplash.com/photo-1523301343968-6a6ebf63c672?ixlib=rb-4.0.3&auto=format&fit=crop&w=1920&q=80");
        background-size: cover;
    }
    
    /* Overlay untuk membuat konten lebih terbaca (Glassmorphism) */
    .main .block-container {
        background: rgba(255, 255, 255, 0.85);
        padding: 3rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        margin-top: 2rem;
        margin-bottom: 2rem;
    }

    /* Styling Judul */
    h1 {
        color: #2e7d32;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        text-align: center;
        font-weight: 700;
    }

    /* Styling Button */
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #2e7d32 !important;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #1b5e20 !important;
        transform: scale(1.02);
    }

    /* Menyesuaikan border uploader */
    .stFileUploader {
        border: 2px dashed #2e7d32;
        border-radius: 15px;
        padding: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- FUNGSI LOAD MODEL ---
@st.cache_resource # Cache agar tidak loading berulang kali
def load_assets():
    try:
        model = tf.keras.models.load_model('Model.h5')
        with open('label_map.pkl', 'rb') as f:
            label_map = pickle.load(f)
        idx_to_label = {v: k for k, v in label_map.items()}
        return model, idx_to_label
    except Exception as e:
        st.error(f"Gagal memuat file: {e}")
        return None, None

model, idx_to_label = load_assets()

# --- FUNGSI PREDIKSI ---
def predict_disease(img, model, idx_to_label):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(prediction, axis=1)[0]
    confidence = np.max(prediction)
    
    return idx_to_label[predicted_class], confidence

# --- UI CONTENT ---
st.title("🌿 PlantCare AI: Detektor Penyakit Daun")
st.write("<p style='text-align: center;'>Identifikasi kesehatan tanaman Anda secara instan menggunakan teknologi Deep Learning.</p>", unsafe_allow_html=True)

st.markdown("---")

# Menggunakan kolom untuk membagi layout
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📸 Upload Gambar")
    uploaded_file = st.file_uploader(
        "Seret atau pilih gambar daun tanaman...", 
        type=["jpg", "jpeg", "png"]
    )
    
    if uploaded_file is not None:
        try:
            img = Image.open(uploaded_file)
            # Menampilkan preview dengan ukuran yang pas
            st.image(img, caption="Gambar yang dipilih", use_container_width=True)
        except UnidentifiedImageError:
            st.error("File bukan gambar yang valid.")

with col2:
    st.subheader("🔍 Analisis")
    if uploaded_file is not None:
        if st.button("Mulai Deteksi", type="primary"):
            with st.spinner("Sedang menganalisis daun..."):
                try:
                    label, confidence = predict_disease(img, model, idx_to_label)
                    
                    # Hasil dalam box menarik
                    st.success(f"### Hasil: {label}")
                    
                    # Tampilan Metrik
                    st.metric(
                        label="Tingkat Keyakinan (Confidence)", 
                        value=f"{confidence*100:.2f}%"
                    )

                    # Penjelasan Tambahan
                    if "sehat" in label.lower():
                        st.balloons()
                        st.info("Kabar baik! Tanaman Anda terlihat dalam kondisi prima. Tetap jaga penyiraman dan nutrisinya.")
                    else:
                        st.warning(f"Terdeteksi gejala **{label}**. Disarankan untuk melakukan isolasi pada tanaman agar tidak menyebar ke tanaman lain.")
                        
                except Exception as e:
                    st.error(f"Terjadi kesalahan: {e}")
    else:
        st.info("Silakan upload gambar di panel kiri terlebih dahulu untuk melihat hasil analisis.")

# Footer
st.markdown("---")
st.write("<p style='text-align: center; color: grey;'>© 2024 PlantCare AI Project - Solusi Pertanian Cerdas</p>", unsafe_allow_html=True)
