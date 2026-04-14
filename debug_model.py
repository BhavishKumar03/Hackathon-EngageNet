import tensorflow as tf
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt

# Load the model
model_path = 'engagenet_model_trained.h5'
if not os.path.exists(model_path):
    model_path = 'engagenet_model_fixed.h5'
    if not os.path.exists(model_path):
        model_path = 'engagenet_model.h5'
        if not os.path.exists(model_path):
            model_path = 'engagenet_model.keras'

model = tf.keras.models.load_model(model_path, compile=False)

class_names = ['Looking Away', 'bored', 'confused', 'drowsy', 'frustrated']

def preprocess_image(image):
    image = image.resize((224, 224))
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

def predict_image_data(image):
    processed_image = preprocess_image(image)
    pred = model.predict(processed_image, verbose=0)[0]
    class_idx = np.argmax(pred)
    prediction = class_names[class_idx]
    confidence = float(pred[class_idx])
    return prediction, confidence, pred

# Test on a few images from each category
dataset_path = 'Student-engagement-dataset'

print("Testing model predictions on dataset images:")
print("=" * 50)

for category in class_names:
    category_path = os.path.join(dataset_path, category)
    if os.path.exists(category_path):
        images = os.listdir(category_path)[:3]  # Test first 3 images per category
        print(f"\n{category.upper()}:")
        for img_file in images:
            img_path = os.path.join(category_path, img_file)
            try:
                image = Image.open(img_path)
                prediction, confidence, all_preds = predict_image_data(image)
                print(f"  {img_file}: {prediction} ({confidence:.2f}) - All: {all_preds}")
            except Exception as e:
                print(f"  Error with {img_file}: {e}")

print("\n" + "=" * 50)
print("Model architecture:")
model.summary()