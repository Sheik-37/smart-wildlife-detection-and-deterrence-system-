import numpy as np
from tensorflow.keras.models import load_model as keras_load_model
from tensorflow.keras.preprocessing import image as keras_image

ANIMALS = ["bear", "bison", "cat", "dog", "elephant",
"fox", "hippopotamus", "hyena", "leopard", "lion", "ox", "rhinoceros",
"snake", "tiger", "wolf"]

model = None

def load_model(path):
    global model
    model = keras_load_model(path)

def detect(image):
    image = keras_image.smart_resize(image, (255, 255))
    input_data = image.astype('float32') / 255.0  # Normalize to [0,1]
    input_data = np.expand_dims(input_data, axis=0)
    
    # Make prediction
    predictions = model.predict(input_data)[0]
    best_idx = np.argmax(predictions)
    
    if predictions[best_idx] > 0.7:
        return ANIMALS[best_idx], predictions[best_idx]
    return None