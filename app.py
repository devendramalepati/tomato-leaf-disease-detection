import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

base_dir = Path(__file__).resolve().parent
model_path = base_dir / "models" / "tomato_model.keras"

class_names = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

st.set_page_config(page_title="Tomato Leaf Disease Detection")
st.title("Tomato Leaf Disease Detection")
st.write("Upload a tomato leaf photo and the model will tell you the disease.")

model = tf.keras.models.load_model(model_path)

uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    img = img.convert("RGB")
    st.image(img, caption="Uploaded leaf", use_column_width=True)

    if st.button("Predict"):
        resized = img.resize((128, 128))
        arr = np.array(resized) / 255.0
        arr = np.expand_dims(arr, axis=0)

        preds = model.predict(arr)
        best = int(np.argmax(preds[0]))
        confidence = float(preds[0][best]) * 100

        st.success("Prediction: " + class_names[best])
        st.write("Confidence: " + str(round(confidence, 2)) + "%")

        st.write("All classes:")
        for i, name in enumerate(class_names):
            st.write(name, "-", str(round(float(preds[0][i]) * 100, 2)) + "%")
