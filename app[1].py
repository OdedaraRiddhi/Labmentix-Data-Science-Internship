"/content/best_aerial_object_model.keras"
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Aerial Object Classification",
    page_icon="🛩️",
    layout="centered"
)

# Application title
st.title("Aerial Object Classification")
st.write("Bird and Drone Image Classification using MobileNetV2")

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "/content/best_aerial_object_model.keras"
    )

model = load_model()

# Upload image
uploaded_file = st.file_uploader(
    "Upload an Aerial Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    image = image.resize((224, 224))
    image_array = np.array(image).astype("float32") / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    # Prediction
    if st.button("Predict Image"):

        prediction = model.predict(image_array)

        class_names = ["Bird", "Drone"]

        predicted_index = np.argmax(prediction[0])
        predicted_class = class_names[predicted_index]
        confidence = float(prediction[0][predicted_index]) * 100

        st.success(f"Prediction: {predicted_class}")
        st.metric("Confidence Score", f"{confidence:.2f}%")

        st.write("Classification Result:")
        st.progress(float(prediction[0][predicted_index]))
