import tensorflow as tf

try:
    model = tf.keras.models.load_model('engagenet_model.keras')
    print("Model loaded successfully from .keras!")
    model.summary()
except Exception as e:
    print('Load error from .keras:', repr(e))
    try:
        model = tf.keras.models.load_model('engagenet_model.h5')
        print("Model loaded successfully from .h5!")
        model.summary()
    except Exception as e2:
        print('Load error from .h5:', repr(e2))