import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path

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
    inputs = keras.Input(shape=(img_height, img_width, 3))

    x = layers.Rescaling(1.0 / 255)(inputs)

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(5, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="EngageNet")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),  # Increased learning rate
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
    epochs = 5  # Reduced epochs for faster training

    train_ds, val_ds, class_names = build_dataset(data_dir, img_height, img_width, batch_size)
    print("Classes:", class_names)

    model = build_model(img_height, img_width)
    model.summary()

    # Calculate class weights to handle imbalance
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np

    # Get labels for computing class weights
    train_labels = []
    for images, labels in train_ds:
        train_labels.extend(np.argmax(labels.numpy(), axis=1))
        if len(train_labels) > 1000:  # Sample enough for class weights
            break

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights = dict(enumerate(class_weights))
    print("Class weights:", class_weights)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,  # Add class weights
    )

    save_path = 'engagenet_model_trained.h5'
    model.save(save_path)
    print(f"Model saved to: {save_path}")