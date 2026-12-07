from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model


APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "uzum_hastalik_model.h5"
CLASS_NAMES = ["Black Rot", "ESCA", "Healthy", "Leaf Blight"]
IMAGE_SIZE = (64, 64)


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {MODEL_PATH}")
    return load_model(MODEL_PATH, compile=False)


st.set_page_config(page_title="Üzüm Yaprağı Hastalık Tahmini", page_icon="🍇")
st.title("🍇 Üzüm Yaprağı Hastalık Tahmini")
st.write("Bir üzüm yaprağı görseli yükleyin; model hastalık sınıfını tahmin etsin.")

uploaded_file = st.file_uploader(
    "Üzüm yaprağı görseli seçin", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.error("Görsel okunamadı. Başka bir JPG veya PNG dosyası deneyin.")
    else:
        st.image(
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
            caption="Yüklenen üzüm yaprağı",
            width=400,
        )

        if st.button("Tahmin et", type="primary"):
            try:
                model = get_model()
                resized = cv2.resize(image_bgr, IMAGE_SIZE)

                # Notebook'ta OpenCV BGR görüntüler 64x64 boyutunda,
                # 0-255 aralığında modele verilmiş; aynı dönüşümü uyguluyoruz.
                batch = np.expand_dims(resized, axis=0)
                probabilities = model.predict(batch, verbose=0)[0]

                if len(probabilities) != len(CLASS_NAMES):
                    st.error(
                        f"Model {len(probabilities)} çıktı üretiyor; uygulamada "
                        f"{len(CLASS_NAMES)} sınıf tanımlı. Model ve etiketleri kontrol edin."
                    )
                else:
                    best_index = int(np.argmax(probabilities))
                    st.success(f"Tahmin: **{CLASS_NAMES[best_index]}**")
                    st.write(f"Güven skoru: **{probabilities[best_index] * 100:.2f}%**")
                    st.subheader("Sınıflara göre olasılıklar")
                    st.bar_chart(
                        {
                            name: float(probability)
                            for name, probability in zip(CLASS_NAMES, probabilities)
                        }
                    )
            except Exception as exc:
                st.error(f"Tahmin sırasında hata oluştu: {exc}")

st.caption("Model, üzüm hastalığı sınıflandırma notebook'unda eğitilen CNN'dir.")
