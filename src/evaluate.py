import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

base_dir = Path(__file__).resolve().parent.parent
val_dir = base_dir / "data" / "val"
model_path = base_dir / "models" / "tomato_model.keras"

img_size = (128, 128)
batch_size = 32


def main():
    model = tf.keras.models.load_model(model_path)

    val_data = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False
    )

    class_names = val_data.class_names
    rescale = tf.keras.layers.Rescaling(1.0 / 255)
    val_data = val_data.map(lambda x, y: (rescale(x), y))

    loss, accuracy = model.evaluate(val_data)
    print("Validation loss:", loss)
    print("Validation accuracy:", accuracy)

    true_labels = []
    predicted_labels = []

    for images, labels in val_data:
        preds = model.predict(images, verbose=0)
        predicted = np.argmax(preds, axis=1)
        true_labels.extend(labels.numpy())
        predicted_labels.extend(predicted)

    print()
    print(classification_report(true_labels, predicted_labels, target_names=class_names))
    print("Confusion matrix:")
    print(confusion_matrix(true_labels, predicted_labels))


if __name__ == "__main__":
    main()
