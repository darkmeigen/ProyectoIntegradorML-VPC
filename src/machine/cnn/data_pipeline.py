import os
import tensorflow as tf
import pandas as pd

def parse_image(file_path, label):
    """Carga y preprocesa una imagen compatible con VGG16."""
    image = tf.io.read_file(file_path)
    # Decodificar imagen (soporta bmp, gif, jpeg, png)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    # Redimensionar a 224x224 (tamaño esperado por VGG16)
    image = tf.image.resize(image, [224, 224])
    # Preprocesamiento específico de VGG16 (centrado respecto a medias de ImageNet)
    image = tf.keras.applications.vgg16.preprocess_input(image)
    return image, label

def get_data_augmentation():
    """Retorna un modelo Sequential con capas de aumento de datos."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomTranslation(height_factor=0.05, width_factor=0.05),
        tf.keras.layers.RandomZoom(height_factor=0.05, width_factor=0.05),
    ], name="data_augmentation")

from pathlib import Path
base_dir = Path(__file__).resolve().parents[3]

# Resolver ruta absoluta usando pathlib y validar existencia
def resolve_path(rel_path):
    full_path = base_dir / 'data' / 'raw' / rel_path
    if not full_path.exists():
        raise FileNotFoundError(f"[ERROR] Imagen no encontrada: {full_path}")
    return str(full_path)

def create_dataset(csv_path, split_name, batch_size=32, augment=False):
    """Crea un tf.data.Dataset a partir del CSV de partición."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"El archivo {csv_path} no existe.")
        
    df = pd.read_csv(csv_path)
    split_df = df[df['split'] == split_name]
    
    if len(split_df) == 0:
        raise ValueError(f"No se encontraron imágenes para el split: {split_name}")

    file_paths = [resolve_path(p) for p in split_df['relative_path'].values]
    labels = split_df['class_id'].values
    
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    
    # Shuffle solo para training
    if split_name == 'train':
        dataset = dataset.shuffle(buffer_size=len(file_paths), seed=42)
        
    # Map para cargar y preprocesar la imagen (en paralelo)
    dataset = dataset.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Aplicar batching
    dataset = dataset.batch(batch_size)
    
    # Aplicar aumento de datos si se solicita (solo en train)
    if augment:
        data_augmentation = get_data_augmentation()
        # Se mapea el augmentation sobre el batch entero para mayor eficiencia
        dataset = dataset.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
        
    # Prefetch para solapar I/O y cómputo
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset, len(split_df)
