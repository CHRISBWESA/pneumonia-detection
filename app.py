import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io

st.set_page_config(page_title="Pneumonia Detection", page_icon="🫁", layout="centered")

@st.cache_resource
def load_model():
    model = tf.saved_model.load("pneumonia_web_model")
    return model.signatures["serving_default"]

def preprocess_image(image):
    image = image.resize((224, 224))
    image = image.convert("RGB")
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    return img_array

def predict(model_fn, image):
    input_tensor = tf.convert_to_tensor(image)
    result = model_fn(keras_tensor_154=input_tensor)
    prob = float(result["output_0"][0][0])
    return prob

model_fn = load_model()

st.title("🫁 Pneumonia Detection from Chest X-Ray")
st.write("Upload a chest X-ray image to detect pneumonia")

uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded X-Ray", use_column_width=True)
    
    with st.spinner("Analyzing..."):
        processed = preprocess_image(image)
        prob = predict(model_fn, processed)
    
    st.markdown("---")
    if prob > 0.5:
        st.error(f"🦠 **PNEUMONIA DETECTED** (Confidence: {prob:.1%})")
    else:
        st.success(f"✅ **NORMAL** (Confidence: {1-prob:.1%})")
    
    st.progress(prob)
    st.caption(f"Probability of Pneumonia: {prob:.1%}")

st.markdown("---")
st.caption("Model: MobileNetV2 | For demo purposes only - not for clinical use")