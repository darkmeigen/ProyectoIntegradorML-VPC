import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, recall_score
import seaborn as sns
from tensorflow.keras.models import load_model
from src.machine.cnn.mobilenetv2_friend.config import MODELS_DIR, RESULTS_DIR, SEED, CLASS_NAMES
from src.machine.cnn.mobilenetv2_friend.data_loader import get_data_loaders

def evaluate_model():
    run_models_dir = MODELS_DIR / f"seed_{SEED}"
    run_results_dir = RESULTS_DIR / f"seed_{SEED}"
    best_model_path = run_models_dir / "best_model.keras"
    
    if not best_model_path.exists():
        print(f"ERROR: {best_model_path} no existe.")
        return
        
    model = load_model(str(best_model_path))
    
    _, val_gen, _ = get_data_loaders()
    
    # Predecir
    y_pred_prob = model.predict(val_gen)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = val_gen.classes
    
    # Calcular métricas
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    recalls = recall_score(y_true, y_pred, average=None)
    min_recall = np.min(recalls)
    max_recall = np.max(recalls)
    diff_recall = max_recall - min_recall
    
    metrics = {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "balanced_accuracy": float(balanced_acc),
        "min_recall": float(min_recall),
        "max_recall": float(max_recall),
        "diff_recall": float(diff_recall),
        "class_recalls": {CLASS_NAMES[i]: float(recalls[i]) for i in range(len(CLASS_NAMES))}
    }
    
    with open(run_results_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    # Matriz de Confusión
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = confusion_matrix(y_true, y_pred, normalize='true')
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix - MobileNetV2 Friend')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.savefig(run_results_dir / "confusion_matrix.png")
    plt.close()
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Normalized Confusion Matrix - MobileNetV2 Friend')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.savefig(run_results_dir / "confusion_matrix_normalized.png")
    plt.close()
    
    # Guardar predicciones
    df_preds = pd.DataFrame({
        "image_id": [Path(p).name.replace('_clahe.png', '') for p in val_gen.filepaths],
        "true_class": [CLASS_NAMES[y] for y in y_true],
        "pred_class": [CLASS_NAMES[y] for y in y_pred]
    })
    # Add probabilities
    for i, cls in enumerate(CLASS_NAMES):
        df_preds[f"prob_{cls}"] = y_pred_prob[:, i]
        
    df_preds.to_csv(run_results_dir / "predictions_validation.csv", index=False)
    
    print(f"Evaluación finalizada. Métricas y matrices guardadas en {run_results_dir}")
    print(f"F1 Macro: {f1_macro:.4f}, Balanced Acc: {balanced_acc:.4f}, Min Recall: {min_recall:.4f}")

if __name__ == "__main__":
    evaluate_model()
