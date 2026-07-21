import os
import tensorflow as tf
import pandas as pd
import numpy as np

def predict_single_image(model, image_path):
    """Carga y procesa una imagen individual, retorna la predicción."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Imagen no encontrada: {image_path}")
        
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    image = tf.keras.applications.vgg16.preprocess_input(image)
    
    # Expandir dimensiones para simular un batch
    image_batch = tf.expand_dims(image, axis=0)
    
    predictions = model.predict(image_batch, verbose=0)
    return predictions

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    models_dir = os.path.join(base_dir, 'models', 'cnn')
    split_csv = os.path.join(base_dir, 'data', 'metadata', 'split.csv')
    
    # Cargar una imagen de prueba desde el split
    df = pd.read_csv(split_csv)
    # Seleccionamos la primera imagen del split para hacer una prueba
    test_image_row = df.iloc[0]
    
    old_path = test_image_row['relative_path']
    parts = old_path.replace('\\', '/').split('/')
    if len(parts) >= 3:
        rel_part = os.path.join(*parts[-3:])
    else:
        rel_part = old_path
    
    image_path = os.path.join(base_dir, 'data', 'raw', rel_part)
    expected_class = test_image_row['class_id']
    expected_name = test_image_row['class_name']
    
    print(f"[INFO] Imagen de prueba: {image_path}")
    print(f"[INFO] Clase real: {expected_class} ({expected_name})")
    
    # 1. Prueba de carga .keras
    keras_model_path = os.path.join(models_dir, 'final_model.keras')
    print(f"\n[INFO] Cargando modelo .keras desde: {keras_model_path}")
    try:
        model_keras = tf.keras.models.load_model(keras_model_path)
        print("[OK] Modelo .keras cargado exitosamente.")
        preds_keras = predict_single_image(model_keras, image_path)
        pred_class_keras = np.argmax(preds_keras[0])
        print(f"      Predicciones (.keras): {preds_keras[0]}")
        print(f"      Clase predicha: {pred_class_keras}")
    except Exception as e:
        print(f"[ERROR] Falló la carga del modelo .keras: {e}")

    # 2. Prueba de carga .h5
    h5_model_path = os.path.join(models_dir, 'final_model.h5')
    print(f"\n[INFO] Cargando modelo .h5 desde: {h5_model_path}")
    try:
        model_h5 = tf.keras.models.load_model(h5_model_path)
        print("[OK] Modelo .h5 cargado exitosamente.")
        preds_h5 = predict_single_image(model_h5, image_path)
        pred_class_h5 = np.argmax(preds_h5[0])
        print(f"      Predicciones (.h5): {preds_h5[0]}")
        print(f"      Clase predicha: {pred_class_h5}")
    except Exception as e:
        print(f"[ERROR] Falló la carga del modelo .h5: {e}")

if __name__ == "__main__":
    main()
