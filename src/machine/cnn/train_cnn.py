import os
import sys
import time
import json
import psutil
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path

from model import build_vgg16_model
from data_pipeline import create_dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_run', action='store_true', help='Run a short test epoch')
    args = parser.parse_args()
    
    # 1. Configuración de hardware y dispositivo
    physical_devices = tf.config.list_physical_devices('GPU')
    device_used = "GPU" if len(physical_devices) > 0 else "CPU"
    python_version = sys.version
    tf_version = tf.__version__
    
    base_dir = Path(__file__).resolve().parents[3]
    split_csv = base_dir / 'data' / 'metadata' / 'split.csv'
    models_dir = base_dir / 'models' / 'cnn'
    results_dir = base_dir / 'results' / 'cnn'
    
    for d in ['metrics', 'confusion_matrix', 'training_curves', 'predictions']:
        (results_dir / d).mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[INFO] Ejecutando Fase CNN-4 (Entrenamiento) en: {device_used}")
    print(f"[INFO] Python: {python_version}")
    print(f"[INFO] TensorFlow: {tf_version}")
    
    # 2. Cargar Datasets
    batch_size = 16
    train_ds, n_train = create_dataset(str(split_csv), 'train', batch_size=batch_size, augment=True)
    val_ds, n_val = create_dataset(str(split_csv), 'validation', batch_size=batch_size, augment=False)
    
    # Calcular pesos de clase sobre train usando df
    df = pd.read_csv(split_csv)
    train_df = df[df['split'] == 'train']
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(train_df['class_id'].values)
    weights = compute_class_weight('balanced', classes=classes, y=train_df['class_id'].values)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"[INFO] Pesos balanceados calculados: {class_weight}")
    
    # Construir Modelo Base
    model, base_model = build_vgg16_model()
    
    # Callbacks globales
    csv_logger = tf.keras.callbacks.CSVLogger(str(results_dir / 'training_curves' / 'complete_training_history.csv'), append=False)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-6)
    
    total_start_time = time.time()
    
    # --- ETAPA 1: Feature Extraction ---
    print("\n--- ETAPA 1: Feature Extraction (VGG16 Congelado) ---")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
                  
    stage1_ckpt_path = str(models_dir / 'best_model_stage1.keras')
    early_stop_1 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    ckpt_1 = tf.keras.callbacks.ModelCheckpoint(stage1_ckpt_path, monitor='val_loss', save_best_only=True, verbose=1)
    
    epochs_1 = 1 if args.test_run else 20
    s1_start = time.time()
    history_1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_1, 
                          class_weight=class_weight, callbacks=[early_stop_1, ckpt_1, reduce_lr, csv_logger], verbose=1)
    s1_time = time.time() - s1_start
    best_val_loss_stage1 = min(history_1.history['val_loss'])
    print(f"[INFO] Etapa 1 completada en {s1_time:.2f}s. Mejor val_loss: {best_val_loss_stage1:.4f}")
    
    # --- ETAPA 2: Fine-Tuning ---
    if not args.test_run:
        print("\n--- ETAPA 2: Fine-Tuning (Bloque 5 Descongelado) ---")
        # Restablecer el mejor modelo de la Etapa 1
        model = tf.keras.models.load_model(stage1_ckpt_path)
        base_model = model.get_layer('vgg16')
        
        # Descongelar solo block5
        base_model.trainable = True
        for layer in base_model.layers:
            if not layer.name.startswith('block5'):
                layer.trainable = False
                
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
                      
        stage2_ckpt_path = str(models_dir / 'best_model_finetuned.keras')
        early_stop_2 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
        ckpt_2 = tf.keras.callbacks.ModelCheckpoint(stage2_ckpt_path, monitor='val_loss', save_best_only=True, verbose=1)
        
        s2_start = time.time()
        # Cambiamos append=True para continuar el csv log
        csv_logger_s2 = tf.keras.callbacks.CSVLogger(str(results_dir / 'training_curves' / 'complete_training_history.csv'), append=True)
        
        history_2 = model.fit(train_ds, validation_data=val_ds, epochs=10, 
                              class_weight=class_weight, callbacks=[early_stop_2, ckpt_2, reduce_lr, csv_logger_s2], verbose=1)
        s2_time = time.time() - s2_start
        best_val_loss_stage2 = min(history_2.history['val_loss'])
        print(f"[INFO] Etapa 2 completada en {s2_time:.2f}s. Mejor val_loss: {best_val_loss_stage2:.4f}")
        
        # 3. Guardado Final
        best_overall = stage1_ckpt_path if best_val_loss_stage1 < best_val_loss_stage2 else stage2_ckpt_path
    else:
        best_overall = stage1_ckpt_path
        s2_time = 0
        best_val_loss_stage2 = None
        history_2 = None
        
    print(f"\n[INFO] Guardando modelo final basado en menor val_loss ({best_overall})...")
    final_model = tf.keras.models.load_model(best_overall)
    final_keras = str(models_dir / 'final_model.keras')
    final_h5 = str(models_dir / 'final_model.h5')
    final_model.save(final_keras)
    final_model.save(final_h5)
    
    total_time = time.time() - total_start_time
    ram_used = psutil.virtual_memory().used / (1024**3) # GB
    
    # 4. Generar Metadatos
    metadata = {
        "arquitectura": "VGG16_TransferLearning",
        "input_shape": [224, 224, 3],
        "preprocesamiento": "vgg16.preprocess_input",
        "augmentation_en_train": True,
        "clases": ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"],
        "pesos_de_clase": class_weight,
        "dispositivo": device_used,
        "python_version": python_version.split()[0],
        "tf_version": tf_version,
        "batch_size": batch_size,
        "parametros_totales": int(final_model.count_params()),
        "epocas_etapa1": len(history_1.epoch),
        "epocas_etapa2": len(history_2.epoch) if history_2 else 0,
        "tiempos_segundos": {
            "etapa1": s1_time,
            "etapa2": s2_time,
            "total": total_time
        },
        "ram_usada_gb": ram_used,
        "tamano_archivos_mb": {
            "final_model.keras": os.path.getsize(final_keras) / (1024**2),
            "final_model.h5": os.path.getsize(final_h5) / (1024**2)
        }
    }
    with open(models_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print("[OK] Entrenamiento CNN completado exitosamente.")

if __name__ == "__main__":
    main()
