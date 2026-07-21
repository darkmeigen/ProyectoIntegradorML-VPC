from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam
from src.machine.cnn.mobilenetv2_friend.faithful.config import INPUT_SIZE

def build_mobilenetv2_faithful(num_classes=4):
    base_model = MobileNetV2(
        input_shape=(*INPUT_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Comportamiento original:
    base_model.trainable = True
    
    # Congelar todas excepto las últimas 30
    for layer in base_model.layers[:-30]:
        layer.trainable = False
        
    # No se congela explícitamente BatchNormalization en este modelo (comportamiento original)
    
    model = Sequential([
        base_model,
        Flatten(),
        Dense(64, activation='relu', kernel_initializer='he_uniform'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
