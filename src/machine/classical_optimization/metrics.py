import json
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(model, X_val, y_val, class_names=["Afro-ecuadorians", "European", "Indigenous", "Mestizos"]):
    """
    Evalúa el modelo sobre validation y devuelve un diccionario con las métricas.
    """
    y_pred = model.predict(X_val)
    
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1, 2, 3])
    
    # Calcular métricas globales
    acc = accuracy_score(y_val, y_pred)
    b_acc = balanced_accuracy_score(y_val, y_pred)
    p_macro = precision_score(y_val, y_pred, average="macro", zero_division=0)
    r_macro = recall_score(y_val, y_pred, average="macro", zero_division=0)
    f1_mac = f1_score(y_val, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_val, y_pred, average="weighted", zero_division=0)
    
    # Métricas por clase
    p_class = precision_score(y_val, y_pred, average=None, zero_division=0, labels=[0, 1, 2, 3])
    r_class = recall_score(y_val, y_pred, average=None, zero_division=0, labels=[0, 1, 2, 3])
    f1_class = f1_score(y_val, y_pred, average=None, zero_division=0, labels=[0, 1, 2, 3])
    
    # TP, FP, FN, TN por clase
    # cm: filas = verdaderos, columnas = predicciones
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - (fp + fn + tp)
    
    # Specificity = TN / (TN + FP)
    specificity = tn / (tn + fp + 1e-9)
    
    # Cantidad real y predicciones
    real_counts = cm.sum(axis=1)
    pred_counts = cm.sum(axis=0)
    
    class_metrics = {}
    for i, c_name in enumerate(class_names):
        class_metrics[str(i)] = {
            "class_name": c_name,
            "precision": float(p_class[i]),
            "recall_sensitivity": float(r_class[i]),
            "specificity": float(specificity[i]),
            "f1": float(f1_class[i]),
            "tp": int(tp[i]),
            "fp": int(fp[i]),
            "fn": int(fn[i]),
            "tn": int(tn[i]),
            "real_count": int(real_counts[i]),
            "pred_count": int(pred_counts[i])
        }
        
    metrics_dict = {
        "accuracy": float(acc),
        "balanced_accuracy": float(b_acc),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_mac),
        "f1_weighted": float(f1_weighted),
        "class_metrics": class_metrics
    }
    
    return metrics_dict, cm, y_pred

import numpy as np
def plot_confusion_matrix(cm, class_names, output_path, normalize=False):
    plt.figure(figsize=(8, 6))
    
    if normalize:
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        # Replace NaNs with zeros in case of division by zero
        cm_norm = np.nan_to_num(cm_norm)
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
        plt.title('Matriz de Confusión - Validation (Normalizada)')
    else:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('Matriz de Confusión - Validation')
        
    plt.ylabel('Verdadero')
    plt.xlabel('Predicción')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def save_predictions(y_pred, val_df, output_path):
    df_pred = val_df[["image_id", "class_id"]].copy()
    df_pred["predicted_class"] = y_pred
    df_pred.to_csv(output_path, index=False)
