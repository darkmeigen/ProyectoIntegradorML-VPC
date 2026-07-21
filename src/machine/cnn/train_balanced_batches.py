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
from data_pipeline import resolve_path, get_data_augmentation, create_dataset

def create_balanced_train_dataset(csv_path, batch_size=16):
    df = pd.read_csv(csv_path)
    train_df = df[df['split'] == 'train']
    
    datasets = []
    classes = sorted(list(train_df['class_id'].unique()))
    
    for c in classes:
        c_df = train_df[train_df['class_id'] == c]
        file_paths = [resolve_path(p) for p in c_df['relative_path'].values]
        labels = c_df['class_id'].values
        
        ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
        ds = ds.shuffle(buffer_size=len(file_paths), seed=42)
        ds = ds.repeat()
        datasets.append(ds)
        
    weights = [1.0/len(classes)] * len(classes)
    balanced_ds = tf.data.Dataset.sample_from_datasets(datasets, weights=weights, seed=42)
    
    def parse_image(file_path, label):
        image = tf.io.read_file(file_path)
        image = tf.image.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, [224, 224])
        image = tf.keras.applications.vgg16.preprocess_input(image)
        return image, label

    balanced_ds = balanced_ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    balanced_ds = balanced_ds.batch(batch_size)
    
    data_augmentation = get_data_augmentation()
    balanced_ds = balanced_ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    balanced_ds = balanced_ds.prefetch(tf.data.AUTOTUNE)
    
    return balanced_ds

def evaluate_on_validation(model, val_ds, results_dir):
    print("[INFO] Evaluando sobre validation...")
    y_true = []
    y_pred = []
    
    for x, y in val_ds:
        y_true.extend(y.numpy())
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
    plt.title('Confusion Matrix - Balanced Batches (Validation)')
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
    
    models_dir = base_dir / 'models' / 'cnn' / 'experiments' / 'balanced_batches'
    results_dir = base_dir / 'results' / 'cnn' / 'experiments' / 'balanced_batches'
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    batch_size = 16
    steps_per_epoch = 49
    
    # 1. Dataset Diagnóstico para distribución
    print("[INFO] Evaluando distribución del muestreo en 1 época...")
    diag_ds = create_balanced_train_dataset(str(split_csv), batch_size=batch_size)
    sampled_labels = []
    for step, (x, y) in enumerate(diag_ds):
        if step >= steps_per_epoch:
            break
        sampled_labels.extend(y.numpy())
        
    counts = pd.Series(sampled_labels).value_counts().to_dict()
    total = sum(counts.values())
    dist_info = {}
    for c in range(4):
        c_count = counts.get(c, 0)
        c_pct = c_count / total
        diff = c_pct - 0.25
        dist_info[str(c)] = {
            "count": c_count,
            "pct": float(c_pct),
            "diff_from_25_pct": float(diff)
        }
    
    print("[INFO] Distribución esperada 25% por clase:")
    print(json.dumps(dist_info, indent=2))
    
    with open(results_dir / 'sampling_distribution.json', 'w') as f:
        json.dump(dist_info, f, indent=4)
        
    # 2. Entrenar
    train_ds = create_balanced_train_dataset(str(split_csv), batch_size=batch_size)
    val_ds, n_val = create_dataset(str(split_csv), 'validation', batch_size=batch_size, augment=False)
    
    model, base_model = build_vgg16_model()
    
    csv_logger = tf.keras.callbacks.CSVLogger(str(results_dir / 'training_history.csv'), append=False)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-6)
    
    total_start_time = time.time()
    
    # --- ETAPA 1 ---
    print("\n--- EXPERIMENTO B: ETAPA 1 (Feature Extraction) ---")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
                  
    stage1_ckpt = str(models_dir / 'best_model_stage1.keras')
    early_stop_1 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    ckpt_1 = tf.keras.callbacks.ModelCheckpoint(stage1_ckpt, monitor='val_loss', save_best_only=True, verbose=1)
    
    s1_start = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=20, steps_per_epoch=steps_per_epoch,
                   callbacks=[early_stop_1, ckpt_1, reduce_lr, csv_logger], verbose=1)
    s1_time = time.time() - s1_start
    best_val_1 = min(h1.history['val_loss'])
    
    # --- ETAPA 2 ---
    print("\n--- EXPERIMENTO B: ETAPA 2 (Fine-Tuning) ---")
    model = tf.keras.models.load_model(stage1_ckpt)
    base_model = model.get_layer('vgg16')
    base_model.trainable = True
    for layer in base_model.layers:
        if not layer.name.startswith('block5'):
            layer.trainable = False
            
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
                  
    stage2_ckpt = str(models_dir / 'best_model_finetuned.keras')
    early_stop_2 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    ckpt_2 = tf.keras.callbacks.ModelCheckpoint(stage2_ckpt, monitor='val_loss', save_best_only=True, verbose=1)
    
    csv_logger_s2 = tf.keras.callbacks.CSVLogger(str(results_dir / 'training_history.csv'), append=True)
    
    s2_start = time.time()
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=10, steps_per_epoch=steps_per_epoch,
                   callbacks=[early_stop_2, ckpt_2, reduce_lr, csv_logger_s2], verbose=1)
    s2_time = time.time() - s2_start
    best_val_2 = min(h2.history['val_loss'])
    
    best_overall = stage1_ckpt if best_val_1 < best_val_2 else stage2_ckpt
    
    print(f"\n[INFO] Modelo final seleccionado: {best_overall}")
    final_model = tf.keras.models.load_model(best_overall)
    final_keras = str(models_dir / 'best_model.keras')
    final_model.save(final_keras)
    
    total_time = time.time() - total_start_time
    
    # 3. Evaluación
    metrics = evaluate_on_validation(final_model, val_ds, results_dir)
    
    metadata = {
        "experimento": "Balanced Batches",
        "seed": 42,
        "tf_version": tf.__version__,
        "dispositivo": "GPU" if len(tf.config.list_physical_devices('GPU')) > 0 else "CPU",
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "arquitectura": "VGG16_TransferLearning",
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
        
    print("[OK] Experimento B (Balanced Batches) completado.")

if __name__ == "__main__":
    main()
