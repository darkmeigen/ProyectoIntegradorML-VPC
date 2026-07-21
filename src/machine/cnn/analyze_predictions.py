import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, accuracy_score
from data_pipeline import create_dataset

def main():
    base_dir = Path(__file__).resolve().parents[3]
    models_dir = base_dir / 'models' / 'cnn' / 'debug'
    split_csv = base_dir / 'data' / 'metadata' / 'split.csv'
    out_dir = base_dir / 'results' / 'cnn' / 'logs'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Cargar modelo
    model_path = models_dir / 'test_run_model.keras'
    if not model_path.exists():
        print(f"[ERROR] No se encontró el modelo: {model_path}")
        return
        
    model = tf.keras.models.load_model(str(model_path))
    
    # Crear dataset de validación sin shuffle para mapear 1 a 1 con el CSV
    # Como create_dataset() aplica prefetch y batch, las etiquetas se mantendrán en orden original
    val_ds, val_size = create_dataset(str(split_csv), 'validation', batch_size=16, augment=False)
    
    # Necesitamos cargar el DataFrame para comparar exactamente en orden
    df = pd.read_csv(split_csv)
    val_df = df[df['split'] == 'validation'].copy()
    
    y_true = []
    y_pred = []
    
    # Predecir
    for x, y in val_ds:
        preds = model.predict(x, verbose=0)
        y_true.extend(y.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    acc = accuracy_score(y_true, y_pred)
    
    # Conteo de predicciones por clase
    unique, counts = np.unique(y_pred, return_counts=True)
    pred_counts = {int(u): int(c) for u, c in zip(unique, counts)}
    most_predicted = int(unique[np.argmax(counts)]) if len(counts) > 0 else -1
    
    dist_info = {
        "total_predictions": len(y_pred),
        "accuracy": float(acc),
        "predictions_by_class": pred_counts,
        "most_predicted_class": most_predicted
    }
    
    with open(out_dir / 'test_run_prediction_distribution.json', 'w') as f:
        json.dump(dist_info, f, indent=4)
        
    # Guardar 10 ejemplos
    val_df['predicted_class'] = y_pred
    examples = val_df[['image_id', 'class_name', 'class_id', 'predicted_class']].head(10)
    examples.to_csv(out_dir / 'test_run_predictions.csv', index=False)
    
    # Matriz de Confusión
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Test Run Confusion Matrix')
    plt.savefig(out_dir / 'test_run_confusion_matrix.png')
    plt.close()
    
    print("[OK] Análisis de predicciones completado en results/cnn/logs/")

if __name__ == "__main__":
    main()
