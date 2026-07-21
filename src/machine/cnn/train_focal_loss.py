import os
import sys
import time
import json
import psutil
import pandas as pd
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from model import build_vgg16_model
from data_pipeline import create_dataset

def evaluate_on_validation(model, val_ds, results_dir):
    print("[INFO] Evaluando sobre validation...")
    y_true = []
    y_pred = []
    
    # val_ds devuelve (x, one_hot_y) porque lo mapeamos, hay que hacer argmax
    for x, y_onehot in val_ds:
        y_true.extend(np.argmax(y_onehot.numpy(), axis=1))
        preds = model.predict(x, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_mac = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - Focal Loss (Validation)')
    plt.savefig(results_dir / 'confusion_matrix.png')
    plt.close()
    
    classes = sorted(list(set(y_true)))
    class_metrics = {}
    for c in classes:
        tp = cm[c,c]
        fp = np.sum(cm[:,c]) - tp
        fn = np.sum(cm[c,:]) - tp
        tn = np.sum(cm) - tp - fp - fn
        
        prec = tp / (tp + fp) if (tp+fp) > 0 else 0
        rec = tp / (tp + fn) if (tp+fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec+rec) > 0 else 0
        
        class_metrics[str(c)] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1)
        }
    
    metrics = {
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_mac),
        "class_metrics": class_metrics
    }
    
    with open(results_dir / 'validation_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Guardar predicciones crudas
    preds_df = pd.DataFrame({'true_class': y_true, 'predicted_class': y_pred})
    preds_df.to_csv(results_dir / 'validation_predictions.csv', index=False)
    
    return metrics

def main():
    tf.keras.utils.set_random_seed(42)
    
    base_dir = Path(__file__).resolve().parents[3]
    split_csv = base_dir / 'data' / 'metadata' / 'split.csv'
    
    models_dir = base_dir / 'models' / 'cnn' / 'experiments' / 'focal_loss'
    results_dir = base_dir / 'results' / 'cnn' / 'experiments' / 'focal_loss'
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    batch_size = 16
    
    # Calcular vector alpha usando frecuencias inversas normalizadas
    df = pd.read_csv(split_csv)
    train_df = df[df['split'] == 'train']
    counts = train_df['class_id'].value_counts().sort_index()
    total_train = counts.sum()
    
    freqs = counts / total_train
    inv_freqs = 1.0 / freqs
    alpha_vector = (inv_freqs / inv_freqs.sum()).values.tolist()
    print(f"[INFO] Vector alpha calculado: {alpha_vector}")
    
    # 2. Entrenar
    train_ds_raw, n_train = create_dataset(str(split_csv), 'train', batch_size=batch_size, augment=True)
    val_ds_raw, n_val = create_dataset(str(split_csv), 'validation', batch_size=batch_size, augment=False)
    
    # Convertir a one-hot
    def to_one_hot(x, y):
        return x, tf.one_hot(y, depth=4)
        
    train_ds = train_ds_raw.map(to_one_hot, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds_raw.map(to_one_hot, num_parallel_calls=tf.data.AUTOTUNE)
    
    model, base_model = build_vgg16_model()
    
    csv_logger = tf.keras.callbacks.CSVLogger(str(results_dir / 'training_history.csv'), append=False)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-6)
    
    total_start_time = time.time()
    
    # --- ETAPA 1 ---
    print("\n--- EXPERIMENTO C: ETAPA 1 (Feature Extraction) ---")
    loss_fn = tf.keras.losses.CategoricalFocalCrossentropy(alpha=alpha_vector, gamma=2.0)
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                  loss=loss_fn,
                  metrics=['categorical_accuracy'])
                  
    stage1_ckpt = str(models_dir / 'best_model_stage1.keras')
    early_stop_1 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    ckpt_1 = tf.keras.callbacks.ModelCheckpoint(stage1_ckpt, monitor='val_loss', save_best_only=True, verbose=1)
    
    s1_start = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=20,
                   callbacks=[early_stop_1, ckpt_1, reduce_lr, csv_logger], verbose=1)
    s1_time = time.time() - s1_start
    best_val_1 = min(h1.history['val_loss'])
    
    # --- ETAPA 2 ---
    print("\n--- EXPERIMENTO C: ETAPA 2 (Fine-Tuning) ---")
    model = tf.keras.models.load_model(stage1_ckpt, custom_objects={'CategoricalFocalCrossentropy': tf.keras.losses.CategoricalFocalCrossentropy})
    base_model = model.get_layer('vgg16')
    base_model.trainable = True
    for layer in base_model.layers:
        if not layer.name.startswith('block5'):
            layer.trainable = False
            
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss=loss_fn,
                  metrics=['categorical_accuracy'])
                  
    stage2_ckpt = str(models_dir / 'best_model_finetuned.keras')
    early_stop_2 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    ckpt_2 = tf.keras.callbacks.ModelCheckpoint(stage2_ckpt, monitor='val_loss', save_best_only=True, verbose=1)
    
    csv_logger_s2 = tf.keras.callbacks.CSVLogger(str(results_dir / 'training_history.csv'), append=True)
    
    s2_start = time.time()
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=10,
                   callbacks=[early_stop_2, ckpt_2, reduce_lr, csv_logger_s2], verbose=1)
    s2_time = time.time() - s2_start
    best_val_2 = min(h2.history['val_loss'])
    
    best_overall = stage1_ckpt if best_val_1 < best_val_2 else stage2_ckpt
    
    print(f"\n[INFO] Modelo final seleccionado: {best_overall}")
    final_model = tf.keras.models.load_model(best_overall, custom_objects={'CategoricalFocalCrossentropy': tf.keras.losses.CategoricalFocalCrossentropy})
    final_keras = str(models_dir / 'best_model.keras')
    final_model.save(final_keras)
    
    total_time = time.time() - total_start_time
    
    # 3. Evaluación
    metrics = evaluate_on_validation(final_model, val_ds, results_dir)
    
    metadata = {
        "experimento": "Focal Loss",
        "seed": 42,
        "tf_version": tf.__version__,
        "dispositivo": "GPU" if len(tf.config.list_physical_devices('GPU')) > 0 else "CPU",
        "batch_size": batch_size,
        "arquitectura": "VGG16_TransferLearning",
        "loss_fn": "CategoricalFocalCrossentropy",
        "gamma": 2.0,
        "alpha_vector": alpha_vector,
        "learning_rates": {"etapa1": 1e-4, "etapa2": 1e-5},
        "epocas_etapa1": len(h1.epoch),
        "epocas_etapa2": len(h2.epoch),
        "mejor_checkpoint": best_overall,
        "tiempos_segundos": {
            "etapa1": s1_time,
            "etapa2": s2_time,
            "total": total_time
        }
    }
    with open(models_dir / 'experiment_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print("[OK] Experimento C (Focal Loss) completado.")

if __name__ == "__main__":
    main()
