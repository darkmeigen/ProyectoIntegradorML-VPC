import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

from src.machine.cnn.mobilenetv2_friend.config import METADATA_DIR, PROCESSED_DIR, INPUT_SIZE, BATCH_SIZE

def get_data_loaders():
    # 1. Leer split
    df_split = pd.read_csv(METADATA_DIR / "split.csv")
    
    # 2. Filtrar train y val. (OJO: test NO se carga)
    df_train = df_split[df_split['split'] == 'train'].copy()
    df_val = df_split[df_split['split'] == 'validation'].copy()
    
    # 3. Construir la ruta de los procesados dinámicamente
    df_train['processed_path'] = df_train['image_id'].apply(lambda x: f"{x}_clahe.png")
    df_val['processed_path'] = df_val['image_id'].apply(lambda x: f"{x}_clahe.png")
    
    # 4. Generadores (Aumentación para train sin shear)
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    
    # 5. Flujos de datos
    train_generator = train_datagen.flow_from_dataframe(
        dataframe=df_train,
        directory=str(PROCESSED_DIR),
        x_col='processed_path',
        y_col='class_name',
        target_size=INPUT_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='sparse',
        shuffle=True,
        seed=42
    )
    
    val_generator = val_datagen.flow_from_dataframe(
        dataframe=df_val,
        directory=str(PROCESSED_DIR),
        x_col='processed_path',
        y_col='class_name',
        target_size=INPUT_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='sparse',
        shuffle=False
    )
    
    # 6. Calcular pesos de clase SOLO sobre train
    classes = np.unique(train_generator.classes)
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=train_generator.classes
    )
    class_weights = dict(zip(classes, class_weights_array))
    
    return train_generator, val_generator, class_weights
