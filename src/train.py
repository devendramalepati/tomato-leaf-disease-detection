import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
train_dir = base_dir / "data" / "train"
val_dir = base_dir / "data" / "val"
model_path = base_dir / "models" / "tomato_model.keras"

img_size = (128, 128)
batch_size = 32
epochs = 10
num_classes = 10


def load_data():
    train_data = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=img_size,
        batch_size=batch_size
    )
    val_data = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=img_size,
        batch_size=batch_size
    )

    class_names = train_data.class_names

    rescale = layers.Rescaling(1.0 / 255)
    train_data = train_data.map(lambda x, y: (rescale(x), y))
    val_data = val_data.map(lambda x, y: (rescale(x), y))

    return train_data, val_data, class_names


def build_model():
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3, 3), activation="relu", input_shape=(128, 128, 3)))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


if __name__ == "__main__":
    train_data, val_data, class_names = load_data()
    print("Classes:", class_names)

    model = build_model()
    model.summary()

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs
    )

    model.save(model_path)
    print("Model saved to", model_path)

    loss, accuracy = model.evaluate(val_data)
    print("Validation loss:", loss)
    print("Validation accuracy:", accuracy)
