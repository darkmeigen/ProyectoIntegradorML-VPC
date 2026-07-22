import os
import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[4]))
base_dir_str = str(base_dir)
os.environ["BASE_DIR"] = base_dir_str
os.environ["CONFIG_DIR"] = str(base_dir / "deployment" / "webapp" / "config")
os.environ["MODELS_DIR"] = str(base_dir / "models")
os.environ["RESULTS_DIR"] = str(base_dir / "results")

sys.path.append(str(base_dir / "deployment" / "webapp" / "backend"))
from services.prediction_service import prediction_service

def main():
    base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[4]))
    split_df = pd.read_csv(base_dir / "data/metadata/split.csv")
    val_df = split_df[split_df['split'] == 'validation']
    
    model_path = base_dir / "models/cnn/experiments/sam/selected_model/sam_selected.keras"
    model = tf.keras.models.load_model(str(model_path))
    
    with open(base_dir / "data/metadata/class_mapping.json", "r") as f:
        mapping = json.load(f)
    inv_map = {v: k for k, v in mapping.items()}
    class_order = [inv_map[i] for i in range(4)]
    
    results = []
    
    y_true = []
    y_pred_train = []
    y_pred_backend = []
    
    print(f"Auditing {len(val_df)} validation images...")
    
    for idx, row in val_df.iterrows():
        img_path = base_dir / "data/raw" / row['relative_path']
        real_class_idx = row['class_id']
        y_true.append(real_class_idx)
        
        # 1. Pipeline Original (train_sam.py)
        img_tensor = tf.io.read_file(str(img_path))
        img_tensor = tf.image.decode_jpeg(img_tensor, channels=3)
        img_tensor = tf.image.resize(img_tensor, [224, 224])
        img_tensor = tf.keras.applications.vgg16.preprocess_input(img_tensor)
        
        preds_train = model.predict(tf.expand_dims(img_tensor, 0), verbose=0)[0]
        train_pred_idx = int(np.argmax(preds_train))
        y_pred_train.append(train_pred_idx)
        
        # 2. Pipeline Backend (prediction_service.py)
        with open(img_path, "rb") as f:
            image_bytes = f.read()
            
        backend_result = prediction_service.predict("sam_seed_52", image_bytes)
        backend_probs = backend_result['probabilities']
        preds_backend = np.array([backend_probs[class_order[i]] for i in range(4)])
        backend_pred_idx = class_order.index(backend_result['predicted_class'])
        y_pred_backend.append(backend_pred_idx)
        
        diff = np.max(np.abs(preds_train - preds_backend))
        match = bool(train_pred_idx == backend_pred_idx)
        
        results.append({
            "image_id": row['image_id'],
            "clase_real": inv_map[real_class_idx],
            "probabilidades_pipeline_entrenamiento": str(list(preds_train)),
            "probabilidades_backend": str(list(preds_backend)),
            "clase_predicha_entrenamiento": inv_map[train_pred_idx],
            "clase_predicha_backend": inv_map[backend_pred_idx],
            "diferencia_maxima_absoluta": diff,
            "coincidencia_de_argmax": match
        })
        
    df_res = pd.DataFrame(results)
    out_csv = base_dir / "deployment/webapp/audits/sam_inference/validation_regression.csv"
    df_res.to_csv(out_csv, index=False)
    
    print("\n--- RESUMEN ---")
    matches = df_res['coincidencia_de_argmax'].sum()
    print(f"Coincidencias Argmax: {matches} de {len(val_df)}")
    
    max_diff = df_res['diferencia_maxima_absoluta'].max()
    print(f"Diferencia maxima absoluta: {max_diff}")
    
    f1_mac = f1_score(y_true, y_pred_backend, average='macro', zero_division=0)
    bacc = balanced_accuracy_score(y_true, y_pred_backend)
    acc = accuracy_score(y_true, y_pred_backend)
    
    print(f"Backend F1 Macro: {f1_mac:.4f} (Ref: 0.5953)")
    print(f"Backend BAcc: {bacc:.4f} (Ref: 0.6845)")
    print(f"Backend Acc: {acc:.4f} (Ref: 0.6406)")
    
    cm = confusion_matrix(y_true, y_pred_backend)
    print("Matriz de Confusion Backend:")
    print(cm)
    
    # Check Endpoint full flow with TestClient
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    
    print("\nProbando Endpoint POST /api/predict con 1 imagen de prueba...")
    test_file = base_dir / "data/raw" / val_df.iloc[0]['relative_path']
    with open(test_file, "rb") as f:
        response = client.post("/api/predict/", data={"model_id": "sam_seed_52"}, files={"image": f})
        
    if response.status_code == 200:
        data = response.json()
        probs = list(data['probabilities'].values())
        print(f"API HTTP Endpoint Success. Probabilities sum to: {sum(probs)}")
        print(f"Lengths: {len(probs)}")
        assert len(probs) == 4, "Debe tener 4 probabilidades"
        assert all([0 <= p <= 1 for p in probs]), "Las probabilidades deben estar entre 0 y 1"
        assert np.isclose(sum(probs), 1.0, atol=1e-3), "Las probabilidades deben sumar a 1"
    else:
        print(f"API HTTP Endpoint Failed: {response.text}")

if __name__ == "__main__":
    main()
