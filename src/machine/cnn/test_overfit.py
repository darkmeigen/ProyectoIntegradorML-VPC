import os
import tensorflow as tf
import pandas as pd
from pathlib import Path
from model import build_vgg16_model
from data_pipeline import resolve_path

def parse_image(file_path, label):
    image = tf.io.read_file(file_path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, [224, 224])
    image = tf.keras.applications.vgg16.preprocess_input(image)
    return image, label

def main():
    base_dir = Path(__file__).resolve().parents[3]
    split_csv = base_dir / 'data' / 'metadata' / 'split.csv'
    debug_dir = base_dir / 'models' / 'cnn' / 'debug'
    debug_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(split_csv)
    
    # Tomar 8 imágenes por clase para el overfit test
    samples = []
    for c in df['class_id'].unique():
        c_df = df[df['class_id'] == c].head(8)
        samples.append(c_df)
    overfit_df = pd.concat(samples)
    
    # Preparar tf.dataset
    file_paths = [resolve_path(p) for p in overfit_df['relative_path'].values]
    labels = overfit_df['class_id'].values
    
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    # NO augmentation, shuffle for training
    ds = ds.shuffle(32, seed=42).map(parse_image, num_parallel_calls=tf.data.AUTOTUNE).batch(8).prefetch(tf.data.AUTOTUNE)
    
    model, _ = build_vgg16_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n--- INICIANDO OVERFIT TEST (20 ÉPOCAS, 32 IMÁGENES) ---")
    history = model.fit(ds, epochs=20, verbose=1)
    
    final_acc = history.history['accuracy'][-1]
    print(f"\n[INFO] Accuracy final de sobreajuste: {final_acc:.4f}")
    if final_acc > 0.80:
        print("[OK] El modelo aprende correctamente. No hay problemas de etiquetas.")
    else:
        print("[WARNING] El accuracy de sobreajuste es muy bajo. Podría haber un problema.")
        
    model.save(debug_dir / 'overfit_test_model.keras')
    print("[OK] Modelo de sobreajuste guardado en models/cnn/debug/overfit_test_model.keras")

if __name__ == "__main__":
    main()
