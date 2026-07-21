import tensorflow as tf

def build_vgg16_model(input_shape=(224, 224, 3), num_classes=4):
    """
    Construye el modelo CNN usando Transferencia de Aprendizaje con VGG16.
    """
    # Cargar VGG16 sin las capas Densas superiores, con pesos de ImageNet
    base_model = tf.keras.applications.VGG16(
        weights='imagenet', 
        include_top=False, 
        input_shape=input_shape
    )
    
    # Congelar el modelo base (Etapa 1 de entrenamiento)
    base_model.trainable = False
    
    # Construir la nueva cabeza clasificadora
    inputs = tf.keras.Input(shape=input_shape)
    
    # No es necesario aplicar preprocess_input aquí porque ya se hace en tf.data
    x = base_model(inputs, training=False) 
    
    # GlobalAveragePooling2D en lugar de Flatten reduce drásticamente los parámetros
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    # Capa Densa intermedia con Dropout para prevenir sobreajuste
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    
    # Salida con 4 clases
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs, name="VGG16_TransferLearning")
    return model, base_model

def unfreeze_vgg16_last_block(base_model):
    """
    Descongela el último bloque de convoluciones de VGG16 para Fine-Tuning.
    """
    base_model.trainable = True
    
    # Congelar todo excepto el último bloque (block5)
    for layer in base_model.layers:
        if 'block5' not in layer.name:
            layer.trainable = False
            
    print("[INFO] Bloque 5 de VGG16 descongelado para Fine-Tuning.")
