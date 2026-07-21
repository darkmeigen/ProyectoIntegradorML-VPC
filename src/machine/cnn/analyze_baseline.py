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
    results_dir = base_dir / 'results' / 'cnn' / 'baseline'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    keras_path = str(models_dir / 'best_model_finetuned.keras')
    
    print("[INFO] Cargando modelo .keras (Baseline)...")
    model_keras = tf.keras.models.load_model(keras_path)
    
    val_ds, n_val = create_dataset(str(split_csv), 'validation', batch_size=16, augment=False)
    df = pd.read_csv(split_csv)
    val_df = df[df['split'] == 'validation'].copy()
    
    y_true = []
    y_pred = []
    
    print("[INFO] Generando predicciones sobre validation...")
    for x, y in val_ds:
        y_true.extend(y.numpy())
        preds = model_keras.predict(x, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred)
    classes = sorted(list(set(y_true)))
    
    # Specificity, precision, recall per class
    spec_dict = {}
    tp_dict = {}
    fp_dict = {}
    fn_dict = {}
    tn_dict = {}
    
    for c in classes:
        tn = np.sum(cm) - np.sum(cm[c,:]) - np.sum(cm[:,c]) + cm[c,c]
        fp = np.sum(cm[:,c]) - cm[c,c]
        fn = np.sum(cm[c,:]) - cm[c,c]
        tp = cm[c,c]
        
        spec = tn / (tn + fp) if (tn+fp) > 0 else 0
        spec_dict[str(c)] = float(spec)
        tp_dict[str(c)] = int(tp)
        fp_dict[str(c)] = int(fp)
        fn_dict[str(c)] = int(fn)
        tn_dict[str(c)] = int(tn)
        
    cr_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cr_df = pd.DataFrame(cr_dict).transpose()
    cr_df.to_csv(results_dir / 'validation_class_metrics.csv')
    
    metrics_out = {
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "specificity_per_class": spec_dict,
        "TP_per_class": tp_dict,
        "FP_per_class": fp_dict,
        "FN_per_class": fn_dict,
        "TN_per_class": tn_dict
    }
    
    with open(results_dir / 'validation_metrics.json', 'w') as f:
        json.dump(metrics_out, f, indent=4)
        
    cm_df = pd.DataFrame(cm)
    cm_df.to_csv(results_dir / 'confusion_matrix_validation.csv')
    
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - Baseline Validation')
    plt.savefig(results_dir / 'confusion_matrix_annotated.png')
    plt.close()
    
    val_df['predicted_class'] = y_pred
    val_df.to_csv(results_dir / 'validation_predictions.csv', index=False)
    
    # Cantidad real vs predicha
    real_counts = val_df['class_id'].value_counts().to_dict()
    pred_counts = pd.Series(y_pred).value_counts().to_dict()
    
    pred_dist = {
        "real_counts": {str(k): int(v) for k, v in real_counts.items()},
        "predicted_counts": {str(k): int(v) for k, v in pred_counts.items()}
    }
    with open(results_dir / 'prediction_distribution.json', 'w') as f:
        json.dump(pred_dist, f, indent=4)
        
    print("[OK] Baseline analizado sobre validation.")

if __name__ == "__main__":
    main()
