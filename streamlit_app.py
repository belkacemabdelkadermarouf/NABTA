# streamlit_app.py
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

st.title("🌿 Plant Disease Detector")
st.write("Upload a photo of a plant leaf to identify diseases")

# Load model
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('plant_disease_model.h5')
        return model
    except:
        st.error("Model file not found. Make sure 'plant_disease_model.h5' is in the same folder.")
        return None

model = load_model()

# Upload image
uploaded_file = st.file_uploader("Choose a plant leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Preprocess
    st.write("🔬 Analyzing...")
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict
    if model is not None:
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        st.success(f"**Prediction:** Class {predicted_class}")
        st.info(f"**Confidence:** {confidence:.2%}")
        
        # Show top 5 predictions
        st.write("**Top 5 predictions:**")
        top5 = np.argsort(predictions[0])[-5:][::-1]
        for i, idx in enumerate(top5):
            st.write(f"{i+1}. Class {idx}: {predictions[0][idx]:.2%}")