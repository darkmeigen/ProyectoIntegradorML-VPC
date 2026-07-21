import os
import sys
import json
import time
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from data_pipeline import create_dataset

def main():
    base_dir = Path(__file__).resolve().parents[3]
    split_csv = base_dir / 'data' / 'metadata' / 'split.csv'
    models_dir = base_dir / 'models' / 'cnn'
    results_dir = base_dir / 'results' / 'cnn'
    
    # 1. Validación de modelos keras y h5
    keras_path = str(models_dir / 'final_model.keras')
    h5_path = str(models_dir / 'final_model.h5')
    
    print("[INFO] Cargando modelo .keras...")
    model_keras = tf.keras.models.load_model(keras_path)
    print("[INFO] Cargando modelo .h5...")
    model_h5 = tf.keras.models.load_model(h5_path)
    
    # Cargar test set (sin augment, sin shuffle)
    test_ds, n_test = create_dataset(str(split_csv), 'test', batch_size=16, augment=False)
    df = pd.read_csv(split_csv)
    test_df = df[df['split'] == 'test'].copy()
    
    y_true = []
    y_pred_keras = []
    y_pred_h5 = []
    
    inf_start = time.time()
    
    print("[INFO] Generando predicciones sobre test...")
    for x, y in test_ds:
        y_true.extend(y.numpy())
        preds_k = model_keras.predict(x, verbose=0)
        preds_h = model_h5.predict(x, verbose=0)
        
        y_pred_keras.extend(np.argmax(preds_k, axis=1))
        y_pred_h5.extend(np.argmax(preds_h, axis=1))
        
    inf_time = time.time() - inf_start
    avg_inf = inf_time / n_test
    
    # Verificar equivalencia
    if not np.array_equal(y_pred_keras, y_pred_h5):
        print("[WARNING] Las predicciones de .keras y .h5 difieren.")
    else:
        print("[OK] Las predicciones de .keras y .h5 son idénticas.")
        
    y_pred = np.array(y_pred_keras)
    y_true = np.array(y_true)
    
    # 2. Métricas
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Specificity por clase = TN / (TN + FP)
    classes = sorted(list(set(y_true)))
    spec_dict = {}
    for c in classes:
        tn = np.sum(cm) - np.sum(cm[c,:]) - np.sum(cm[:,c]) + cm[c,c]
        fp = np.sum(cm[:,c]) - cm[c,c]
        spec = tn / (tn + fp) if (tn+fp) > 0 else 0
        spec_dict[str(c)] = float(spec)
        
    cr_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cr_df = pd.DataFrame(cr_dict).transpose()
    cr_df.to_csv(results_dir / 'metrics' / 'classification_report.csv')
    
    metrics_out = {
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "specificity_per_class": spec_dict,
        "inference_time_avg_sec": float(avg_inf),
        "total_inference_time_sec": float(inf_time)
    }
    
    with open(results_dir / 'metrics' / 'cnn_metrics.json', 'w') as f:
        json.dump(metrics_out, f, indent=4)
        
    metrics_df = pd.DataFrame([metrics_out])
    # Convertir dict a string para CSV
    metrics_df['specificity_per_class'] = str(spec_dict)
    metrics_df.to_csv(results_dir / 'metrics' / 'cnn_metrics.csv', index=False)
    
    # 3. Guardar Matriz Confusión
    cm_df = pd.DataFrame(cm)
    cm_df.to_csv(results_dir / 'confusion_matrix' / 'confusion_matrix.csv')
    
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - Final Model')
    plt.savefig(results_dir / 'confusion_matrix' / 'confusion_matrix.png')
    plt.close()
    
    # Guardar predicciones
    test_df['predicted_class'] = y_pred
    test_df.to_csv(results_dir / 'predictions' / 'test_predictions.csv', index=False)
    
    # 4. Curvas de entrenamiento
    history_csv = results_dir / 'training_curves' / 'complete_training_history.csv'
    if history_csv.exists():
        hist = pd.read_csv(history_csv)
        plt.figure()
        plt.plot(hist['loss'], label='train_loss')
        plt.plot(hist['val_loss'], label='val_loss')
        plt.legend()
        plt.title('Complete Training Loss')
        plt.savefig(results_dir / 'training_curves' / 'complete_loss.png')
        plt.close()
        
        plt.figure()
        plt.plot(hist['accuracy'], label='train_acc')
        plt.plot(hist['val_accuracy'], label='val_acc')
        plt.legend()
        plt.title('Complete Training Accuracy')
        plt.savefig(results_dir / 'training_curves' / 'complete_accuracy.png')
        plt.close()
        
    # Añadir a metadatos
    meta_path = models_dir / 'model_metadata.json'
    if meta_path.exists():
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        meta['metricas_finales_test'] = metrics_out
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=4)
            
    print("[OK] Evaluación CNN completada.")

if __name__ == "__main__":
    main()
