"""
Streamlit web app for the fruit-ripeness classifier.

Run:
    streamlit run app_streamlit.py
"""

import os
import sys

import streamlit as st
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from inference import FruitRipenessClassifier  # noqa: E402

st.set_page_config(page_title="Fruit Ripeness Classifier", page_icon="🍎", layout="centered")

STATE_COLOR = {"ripe": "#2ecc71", "unripe": "#f1c40f", "rotten": "#7f4a2f"}
STATE_EMOJI = {"ripe": "✅", "unripe": "🟡", "rotten": "🟤"}


@st.cache_resource
def load_classifier():
    return FruitRipenessClassifier()


st.title("🍎🍊 Fruit Ripeness Classifier")
st.write("Upload a photo of an apple or an orange and the model will tell you whether it's **ripe**, **unripe**, or **rotten**.")

try:
    classifier = load_classifier()
    model_ready = True
except FileNotFoundError as e:
    model_ready = False
    st.error(str(e))
    st.info("Train the model first: `python src/train.py` then `python src/export_onnx.py`")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_container_width=True)

    if model_ready:
        with st.spinner("Analyzing..."):
            result = classifier.predict(image)

        pred = result["prediction"]
        conf = result["confidence"]
        color = STATE_COLOR.get(pred, "#333")
        emoji = STATE_EMOJI.get(pred, "")

        st.markdown(
            f"<h2 style='color:{color};'>{emoji} {pred.upper()} ({conf}% confidence)</h2>",
            unsafe_allow_html=True,
        )

        st.subheader("Full probability breakdown")
        for cls, prob in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
            st.write(f"**{cls}**: {prob}%")
            st.progress(min(int(prob), 100))
    else:
        st.warning("Model not available yet -- see the message above.")

st.divider()
st.caption("Model: EfficientNet-B0 (fine-tuned), served via ONNX Runtime on CPU.")
