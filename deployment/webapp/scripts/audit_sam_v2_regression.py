import os
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Setup environment for backend
base_path = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[2]))
os.environ["BASE_DIR"] = str(base_path)
os.environ["MODELS_DIR"] = str(base_path / "models")
os.environ["RESULTS_DIR"] = str(base_path / "results")
os.environ["DATA_METADATA_DIR"] = str(base_path / "data" / "metadata")
os.environ["CONFIG_DIR"] = str(base_path / "deployment" / "webapp" / "config")

import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score

import sys
backend_path = Path(__file__).resolve().parent.parent / "backend"
sys.path.append(str(backend_path))

from services.model_registry import registry_service
from services.prediction_orchestrator import prediction_orchestrator

def load_split():
    base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[2]))
    split_df = pd.read_csv(base_dir / "data/metadata/split.csv")
    val_df = split_df[split_df['split'] == 'validation']
    return val_df

def get_pipeline_a_probs(model, img_id, class_name):
    # Pipeline congelado (A) - Uses already cropped images and just runs model.predict
    base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[2]))
    crop_path = base_dir / "data/processed/sam_v2_face_crop/validation" / class_name / f"{img_id}.png"
    
    # Keras load_img and img_to_array to mimic exact flow (tf.keras.utils.load_img reads as RGB by default)
    img = tf.keras.utils.load_img(crop_path, target_size=(224, 224))
    x = tf.keras.utils.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = tf.keras.applications.vgg16.preprocess_input(x)
    
    preds = model.predict(x, verbose=0)[0]
    return preds

def get_pipeline_b_probs(img_id, relative_path):
    # Pipeline adapter (B)
    base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[2]))
    source_path = base_dir / "data/raw" / relative_path
    
    with open(source_path, "rb") as f:
        image_bytes = f.read()
        
    res = prediction_orchestrator.predict("sam_v2_face_crop", image_bytes)
    
    class_order = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
    probs = [res["probabilities"][c] for c in class_order]
    return np.array(probs, dtype=np.float32), res["inference_time_ms"]

def get_pipeline_c_probs(img_id, relative_path):
    # Endpoint HTTP (C) - We will simulate the FastAPI flow by using FastAPI TestClient to be fully integrated
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    
    base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[2]))
    source_path = base_dir / "data/raw" / relative_path
    
    start_time = time.time()
    
    with open(source_path, "rb") as f:
        image_bytes = f.read()
    
    # 1. detect-face
    res1 = client.post(
        "/api/predict/sam_v2_face_crop/detect-face",
        files={"image": ("img.jpg", image_bytes, "image/jpeg")}
    )
    if res1.status_code != 200:
        raise ValueError(f"detect-face failed: {res1.text}")
        
    token = res1.json()["crop_token"]
    
    # 2. predict
    res2 = client.post(
        "/api/predict/sam_v2_face_crop/predict",
        json={"crop_token": token},
        follow_redirects=False
    )
    if res2.status_code != 200:
        raise ValueError(f"predict failed: {res2.status_code} {res2.text}")
        
    end_time = time.time()
    data = res2.json()
    
    class_order = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
    probs = [data["probabilities"][c] for c in class_order]
    return np.array(probs, dtype=np.float32), (end_time - start_time) * 1000

def main():
    val_df = load_split()
    
    # Verify 64 images
    if len(val_df) != 64:
        raise ValueError(f"Expected 64 validation images, got {len(val_df)}")
        
    model = registry_service.load_sam_v2_model()
    class_order = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
    
    results = []
    
    all_a_argmax = []
    all_true_idx = []
    
    for idx, row in val_df.iterrows():
        img_id = row['image_id']
        cls_name = row['class_name']
        rel_path = row['relative_path']
        
        true_idx = class_order.index(cls_name)
        
        # A
        probs_a = get_pipeline_a_probs(model, img_id, cls_name)
        
        # B
        probs_b, time_b = get_pipeline_b_probs(img_id, rel_path)
        
        # C
        probs_c, time_c = get_pipeline_c_probs(img_id, rel_path)
        
        # Compare
        argmax_a = int(np.argmax(probs_a))
        argmax_b = int(np.argmax(probs_b))
        argmax_c = int(np.argmax(probs_c))
        
        max_diff_ab = float(np.max(np.abs(probs_a - probs_b)))
        max_diff_bc = float(np.max(np.abs(probs_b - probs_c)))
        max_diff = max(max_diff_ab, max_diff_bc)
        
        is_match = (argmax_a == argmax_b == argmax_c) and (max_diff < 1e-4)
        
        results.append({
            "image_id": img_id,
            "true_class": cls_name,
            "probs_A": probs_a.tolist(),
            "probs_B": probs_b.tolist(),
            "probs_C": probs_c.tolist(),
            "argmax_A": argmax_a,
            "argmax_B": argmax_b,
            "argmax_C": argmax_c,
            "max_diff": max_diff,
            "match": is_match,
            "time_B_ms": time_b,
            "time_C_ms": time_c
        })
        
        all_a_argmax.append(argmax_a)
        all_true_idx.append(true_idx)
        
        print(f"Processed {img_id}: Match={is_match}, Max Diff={max_diff:.8f}")

    # Criterios obligatorios
    df_res = pd.DataFrame(results)
    
    total = len(df_res)
    matches = int(df_res["match"].sum())
    
    cm = confusion_matrix(all_true_idx, all_a_argmax, labels=[0,1,2,3])
    f1 = f1_score(all_true_idx, all_a_argmax, average="macro")
    ba = balanced_accuracy_score(all_true_idx, all_a_argmax)
    
    recalls = []
    for i in range(4):
        true_pos = cm[i, i]
        actual = cm[i].sum()
        recalls.append(true_pos / actual if actual > 0 else 0)
    
    min_recall = float(min(recalls))
    
    out_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[2])) / "deployment" / "webapp" / "audits" / "sam_v2_inference"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # predictions.csv
    df_res.to_csv(out_dir / "predictions.csv", index=False)
    
    # probability_differences.csv
    df_res[["image_id", "max_diff", "match"]].to_csv(out_dir / "probability_differences.csv", index=False)
    
    # confusion_matrix.json
    with open(out_dir / "confusion_matrix.json", "w") as f:
        json.dump({"matrix": cm.tolist(), "labels": class_order}, f)
        
    # execution_environment.json
    with open(out_dir / "execution_environment.json", "w") as f:
        json.dump({
            "tensorflow_version": tf.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__
        }, f)
        
    # test_not_consulted.json
    with open(out_dir / "test_not_consulted.json", "w") as f:
        json.dump({"test_split_accessed": False, "images_checked": 64}, f)
        
    # report.json
    report = {
        "criterios": {
            "64_argmax_coinciden": matches == 64,
            "diff_menor_1e4": float(df_res["max_diff"].max()) < 1e-4,
            "f1_macro": float(f1),
            "balanced_accuracy": float(ba),
            "min_recall": min_recall
        },
        "conclusion": f"{matches} de 64 predicciones coinciden entre el pipeline experimental, el adaptador y el endpoint."
    }
    
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=4)
        
    print(report["conclusion"])

if __name__ == "__main__":
    main()
