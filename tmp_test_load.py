import tensorflow as tf
import os
path='engagenet_model_mobile.h5'
print('exists', os.path.exists(path))
try:
    m=tf.keras.models.load_model(path, compile=False, custom_objects={'TrueDivide': tf.keras.layers.Rescaling})
    print('loaded ok', type(m))
except Exception as e:
    print('error', e)
