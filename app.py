import streamlit as st
import numpy as np

from PIL import Image

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide"
)

model = load_model(
    "models/brain_tumor_cnn.keras"
)

classes = [
    "Glioma Tumor",
    "Meningioma Tumor",
    "No Tumor",
    "Pituitary Tumor"
]

st.title("🧠 Brain Tumor Classification")

uploaded_file = st.file_uploader(
    "Upload MRI Scan",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded MRI",
        use_container_width=True
    )

    image = image.resize(
        (224,224)
    )

    img = img_to_array(image)

    img = img / 255.0

    img = np.expand_dims(
        img,
        axis=0
    )

    prediction = model.predict(
        img,
        verbose=0
    )

    predicted_class = np.argmax(
        prediction
    )

    confidence = float(
        np.max(prediction)
    )

    st.subheader("Prediction")

    st.success(
        f"{classes[predicted_class]}"
    )

    st.metric(
        "Confidence",
        f"{confidence*100:.2f}%"
    )

    st.progress(confidence)