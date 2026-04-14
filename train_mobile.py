import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path
import numpy as np

def build_dataset(data_dir, img_height=224, img_width=224, batch_size=32, seed=123):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        validation_split=0.2,
        subset="training",
        seed=seed,
        image_size=(img_height, img_width),
        batch_size=batch_size,
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=(img_height, img_width),
        batch_size=batch_size,
        shuffle=True,
    )

    class_names = train_ds.class_names

    # Apply data augmentation during training
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    # Apply augmentation to training dataset only
    train_ds = train_ds.map(lambda x, y: (data_augmentation(x), y))

    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names

def build_model(img_height=224, img_width=224):
    # Use MobileNetV2 as base model for better performance
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_height, img_width, 3),
        include_top=False,
        weights='imagenet'
    )

    # Freeze the base model
    base_model.trainable = False

    inputs = keras.Input(shape=(img_height, img_width, 3))

    # Preprocess for MobileNetV2
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    # Base model
    x = base_model(x, training=False)

    # Global average pooling
    x = layers.GlobalAveragePooling2D()(x)

    # Dense layers
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(5, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="EngageNet_MobileNet")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

if __name__ == "__main__":
    data_dir = Path(r"d:/Hackathon/Student-engagement-dataset")
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset path not found: {data_dir}")

    img_height = 224
    img_width = 224
    batch_size = 32
    epochs = 10

    train_ds, val_ds, class_names = build_dataset(data_dir, img_height, img_width, batch_size)
    print("Classes:", class_names)

    model = build_model(img_height, img_width)
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
    )

    save_path = 'engagenet_model_mobile.h5'
    model.save(save_path)
    print(f"Model saved to: {save_path}")