import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Deteksi Umur Tulang",
    page_icon="🦴",
    layout="centered"
)

# --- 1. MEMUAT MODEL (CACHE AGAR CEPAT) ---
@st.cache_resource
def load_model():
    # Pastikan file .h5 ada di satu folder dengan app.py
    model = tf.keras.models.load_model('models/bone_age_model_final.h5')
    return model

# Load model saat aplikasi dibuka
try:
    model = load_model()
except:
    st.error("File 'bone_age_model_final.h5' tidak ditemukan. Pastikan file model ada di folder yang sama.")
    st.stop()

# --- 2. DEFINISI LABEL KELAS ---
# PENTING: Sesuaikan urutan ini dengan output JSON yang Anda catat dari Kaggle tadi.
# Biasanya urut abjad: Early -> Middle -> Late
class_names = {
    0: 'Stage 1 (Early / Anak-anak)',
    1: 'Stage 2 (Middle / Remaja)',
    2: 'Stage 3 (Late / Dewasa Muda)'
}

# --- 3. FUNGSI PREPROCESSING GAMBAR ---
def import_and_predict(image_data, model):
    # Ukuran target WAJIB SAMA dengan saat training (224x224)
    size = (224, 224)
    
    # Resize gambar dengan metode yang halus (LANCZOS)
    image = ImageOps.fit(image_data, size, Image.Resampling.LANCZOS)
    
    # Ubah ke RGB (jika gambar grayscale, harus dijadikan 3 channel)
    image = image.convert('RGB')
    
    # Ubah ke Array numpy
    img = np.asarray(image)
    
    # Normalisasi (SAMA SEPERTI TRAINING: rescale=1./255)
    img = img / 255.0
    
    # Tambah dimensi batch (karena model mengharapkan input [1, 224, 224, 3])
    img = np.expand_dims(img, axis=0)
    
    # Prediksi
    prediction = model.predict(img)
    
    return prediction

# --- 4. TAMPILAN USER INTERFACE (UI) ---
st.title("🦴 Prediksi Pertumbuhan Tulang")
st.write("Upload gambar X-Ray tangan untuk mendeteksi tahap pertumbuhan tulang.")
st.write("---")

# Tombol Upload
file = st.file_uploader("Pilih gambar X-Ray (jpg, png, jpeg)", type=["jpg", "png", "jpeg"])

if file is None:
    st.info("Silakan upload gambar rontgen tangan untuk memulai.")
else:
    # Tampilkan gambar yang diupload
    image = Image.open(file)
    st.image(image, caption='Gambar yang diupload', use_container_width=True)
    
    # Tombol Prediksi
    if st.button("🔍 Analisis Gambar"):
        with st.spinner('Sedang menganalisis struktur tulang...'):
            try:
                # Lakukan prediksi
                predictions = import_and_predict(image, model)
                
                # Ambil index dengan nilai tertinggi
                predicted_class = np.argmax(predictions)
                confidence = np.max(predictions) * 100 # Persentase keyakinan
                
                # Tampilkan Hasil
                st.success(f"Hasil Prediksi: **{class_names[predicted_class]}**")
                st.info(f"Tingkat Keyakinan Model: **{confidence:.2f}%**")
                
                # Tampilkan Grafik Probabilitas
                st.write("---")
                st.write("Detail Probabilitas per Kelas:")
                
                # Membuat bar chart sederhana
                prob_dict = {
                    class_names[0]: float(predictions[0][0]),
                    class_names[1]: float(predictions[0][1]),
                    class_names[2]: float(predictions[0][2])
                }
                st.bar_chart(prob_dict)
                
            except Exception as e:
                st.error(f"Terjadi kesalahan saat memproses gambar: {e}")

# Footer
st.markdown("---")
st.caption("Dibuat dengan TensorFlow & Streamlit")