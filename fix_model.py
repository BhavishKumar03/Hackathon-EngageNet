import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os

# Load the broken model
model_path = 'engagenet_model.h5'
if not os.path.exists(model_path):
    model_path = 'engagenet_model.keras'

print(f"Loading model from {model_path}")
model = tf.keras.models.load_model(model_path, compile=False)

# Create a new inference model without augmentation layers
def create_inference_model(original_model):
    # Create new input
    inputs = keras.Input(shape=(224, 224, 3))

    # Only keep the rescaling layer, remove augmentation
    x = layers.Rescaling(1.0 / 255)(inputs)

    # Copy the weights from the original model layers (skip augmentation layers)
    # Find the first conv layer
    conv_start_idx = 0
    for i, layer in enumerate(original_model.layers):
        if layer.name.startswith('conv2d'):
            conv_start_idx = i
            break

    # Rebuild the model architecture without augmentation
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

    inference_model = keras.Model(inputs=inputs, outputs=outputs, name="EngageNet_Inference")

    # Try to copy weights from the original model
    try:
        # Map layers from original model to new model
        orig_conv_layers = [layer for layer in original_model.layers if layer.name.startswith('conv2d')]
        orig_dense_layers = [layer for layer in original_model.layers if layer.name.startswith('dense')]

        new_conv_layers = [layer for layer in inference_model.layers if layer.name.startswith('conv2d')]
        new_dense_layers = [layer for layer in inference_model.layers if layer.name.startswith('dense')]

        # Copy conv layer weights
        for orig_layer, new_layer in zip(orig_conv_layers, new_conv_layers):
            new_layer.set_weights(orig_layer.get_weights())
            print(f"Copied weights for {new_layer.name}")

        # Copy dense layer weights
        for orig_layer, new_layer in zip(orig_dense_layers, new_dense_layers):
            new_layer.set_weights(orig_layer.get_weights())
            print(f"Copied weights for {new_layer.name}")

        print("Successfully copied weights to inference model")

    except Exception as e:
        print(f"Could not copy weights: {e}")
        print("Will need to retrain the model")
        return None

    return inference_model

# Create and save the inference model
inference_model = create_inference_model(model)

if inference_model is not None:
    inference_model.save('engagenet_model_fixed.h5')
    print("Saved fixed inference model as 'engagenet_model_fixed.h5'")
else:
    print("Failed to create inference model. Please retrain using train_engagenet.py")