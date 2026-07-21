import os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Flatten, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from src.machine.cnn.mobilenetv2_friend.config import INPUT_SIZE, NUM_CLASSES, LEARNING_RATE

def build_mobilenetv2_friend():
    input_shape = (*INPUT_SIZE, 3)
    
    # 1. Base Model
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )
    
    # 2. Congelar capas
    base_model.trainable = True
    
    # Congelar todas excepto las últimas 30
    for layer in base_model.layers[:-30]:
        layer.trainable = False
        
    # Mantener congeladas las capas BatchNormalization en las últimas 30
    for layer in base_model.layers[-30:]:
        if 'BatchNormalization' in layer.__class__.__name__:
            layer.trainable = False
            
    # 3. Cabezal (Head)
    x = base_model.output
    x = Flatten()(x)
    x = Dense(64, activation="relu", kernel_initializer="he_uniform")(x)
    x = Dropout(0.5)(x)
    predictions = Dense(NUM_CLASSES, activation="softmax")(x)
    
    # 4. Modelo final
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # 5. Compilación
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    return model
