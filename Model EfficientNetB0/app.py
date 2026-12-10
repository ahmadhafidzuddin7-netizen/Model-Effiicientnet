# Aplikasi Streamlit - Klasifikasi Makanan Khas Indonesia (EfficientNetB0)
# Jalankan dengan:  streamlit run app.py
#
# File yang harus ada di folder yang sama dengan app.py:
#   - model_makanan_efficientnetb0.keras
#   - class_names.json

import json

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = "model_makanan_efficientnetb0.keras"
CLASS_PATH = "class_names.json"
IMG_SIZE = (224, 224)
THRESHOLD = 0.60  # di bawah ini, aplikasi menampilkan "tidak yakin"

st.set_page_config(page_title="Klasifikasi Makanan Khas Indonesia", page_icon="🍛")


@st.cache_resource
def load_model_and_classes():
    """Model dimuat sekali saja agar aplikasi tidak lambat setiap kali memprediksi."""
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names


def predict(model, image):
    """Mengembalikan probabilitas untuk setiap kelas."""
    image = ImageOps.exif_transpose(image).convert("RGB").resize(IMG_SIZE)
    # Model EfficientNetB0 sudah punya normalisasi di dalamnya,
    # jadi input cukup berupa piksel 0-255 (JANGAN dibagi 255).
    x = np.expand_dims(np.array(image, dtype="float32"), axis=0)
    return model.predict(x, verbose=0)[0]


# ---------------- Tampilan ----------------
st.title("🍛 Klasifikasi Makanan Khas Indonesia")
st.write(
    "Unggah foto makanan, lalu model CNN (transfer learning EfficientNetB0) "
    "akan menebak jenis makanannya."
)

try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.caption("Makanan yang dikenali: " + ", ".join(class_names))

file = st.file_uploader("Pilih foto makanan", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file)
    st.image(image, caption="Foto yang diunggah", use_container_width=True)

    with st.spinner("Menganalisis gambar..."):
        probs = predict(model, image)

    top = int(np.argmax(probs))
    confidence = float(probs[top])

    if confidence < THRESHOLD:
        st.warning(
            f"Model tidak yakin ({confidence:.1%}). Tebakan terdekat: "
            f"**{class_names[top]}**. Pastikan fotonya salah satu dari makanan "
            "yang dikenali dan cukup jelas."
        )
    else:
        st.success(f"Prediksi: **{class_names[top]}** ({confidence:.1%})")

    st.subheader("Probabilitas tiap kelas")
    chart = pd.Series(probs * 100, index=class_names, name="Probabilitas (%)")
    st.bar_chart(chart)

    st.subheader("Tiga prediksi teratas")
    for i in np.argsort(probs)[::-1][:3]:
        st.write(f"{class_names[i]}: {probs[i]:.1%}")
else:
    st.info("Belum ada foto. Unggah foto JPG atau PNG untuk memulai.")

st.markdown("---")
st.caption(
    "Prototipe untuk tugas mata kuliah Kecerdasan Buatan. Model hanya dilatih "
    "untuk enam jenis makanan, sehingga foto makanan lain bisa salah ditebak."
)
