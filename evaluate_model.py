import tensorflow as tf
import numpy as np
from pathlib import Path

# Load model
model = tf.keras.models.load_model('engagenet_model_mobile.keras', compile=False)

# Build dataset using the SAME method as training
data_dir = 'Student-engagement-dataset'

# Use the exact same function as training to load data
val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    labels="inferred",
    label_mode="categorical",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False,
)

class_names = val_ds.class_names
print(f"Classes found: {class_names}")
print(f"Number of classes: {len(class_names)}\n")

# Get all predictions
all_predictions = []
all_labels = []

for images, labels in val_ds:
    predictions = model.predict(images, verbose=0)
    all_predictions.extend(predictions)
    all_labels.extend(labels.numpy())

all_predictions = np.array(all_predictions)
all_labels = np.array(all_labels)

predicted_classes = np.argmax(all_predictions, axis=1)
true_classes = np.argmax(all_labels, axis=1)

# Calculate accuracy
accuracy = np.mean(predicted_classes == true_classes)
print(f'Total images: {len(true_classes)}')
print(f'Overall Accuracy: {accuracy*100:.2f}%')

# Per-class accuracy
print(f'\nPer-Class Accuracy:')
for i, name in enumerate(class_names):
    mask = true_classes == i
    if np.sum(mask) > 0:
        class_acc = np.mean(predicted_classes[mask] == true_classes[mask])
        count = np.sum(mask)
        print(f'  {name}: {class_acc*100:.2f}% ({count} samples)')
    else:
        print(f'  {name}: No samples')
