import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

st.title("🌿 Plant Disease Detector")

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('plant_disease_model.h5')

model = load_model()

# Upload image
uploaded = st.file_uploader("Upload a plant leaf photo", type=["jpg", "png", "jpeg"])

if uploaded:
    image = Image.open(uploaded).resize((224, 224))
    st.image(image, caption="Your Image")
    
    # Predict
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array)[0]
    confidence = np.max(predictions)
    class_idx = np.argmax(predictions)
    
    st.write(f"**Prediction:** Class {class_idx}")
    st.write(f"**Confidence:** {confidence:.2%}")