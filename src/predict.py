import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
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


def predict_image(img_path):
    model = tf.keras.models.load_model(model_path)

    img = image.load_img(img_path, target_size=(128, 128), color_mode="rgb")
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    best_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][best_index]) * 100

    print("Image:", img_path)
    print("Prediction:", class_names[best_index])
    print("Confidence:", round(confidence, 2), "%")

    print()
    print("All predictions:")
    for i, name in enumerate(class_names):
        print(name, ":", round(float(predictions[0][i]) * 100, 2), "%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <image_path>")
        print("Example: python src/predict.py data/val/Tomato___healthy/image.jpg")
        sys.exit(1)

    predict_image(sys.argv[1])
