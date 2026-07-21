import os
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

# 5 parents to reach the project root
base_dir = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.append(str(base_dir / "deployment/webapp/backend"))

os.environ["BASE_DIR"] = str(base_dir)
os.environ["MODELS_DIR"] = str(base_dir / "models")
os.environ["RESULTS_DIR"] = str(base_dir / "results")
os.environ["DATA_METADATA_DIR"] = str(base_dir / "data/metadata")
os.environ["CONFIG_DIR"] = str(base_dir / "deployment/webapp/config")

from fastapi.testclient import TestClient
from app import app
from services.prediction_service import prediction_service
from services.model_registry import registry_service

def main():
    registry_service.registry["sam_v2_face_crop"]["inference_available"] = True
    
    val_dir = base_dir / "data/raw/Validation"
    metrics_path = base_dir / "results/cnn/experiments/sam_v2_face_crop/final_comparison/metrics_by_seed.csv"
    audit_dir = base_dir / "deployment/webapp/audits/sam_v2_inference"
    audit_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load the original pipeline data
    # To do A, we need to replicate the exact official pipeline
    # B is prediction_service directly
    # C is the HTTP endpoint
    
    import tensorflow as tf
    model_path = base_dir / "results/cnn/experiments/sam_v2_face_crop/seed_62/stage_2_best.keras"
    official_model = tf.keras.models.load_model(model_path)
    
    from mtcnn import MTCNN
    detector = MTCNN()
    
    class_order = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
    
    client = TestClient(app)
    
    results = []
    
    split_csv = base_dir / "data/metadata/split.csv"
    df = pd.read_csv(split_csv)
    val_df = df[df["split"] == "validation"]
    
    total_images = 0
    matches = 0
    max_diff = 0.0
    
    for idx, row in val_df.iterrows():
        class_name = row["class_name"]
        rel_path = row["relative_path"]
        img_path = base_dir / "data/raw" / rel_path
        
        if not img_path.exists():
            continue
            
        total_images += 1
        
        # --- A. OFFICIAL PIPELINE ---
        img = Image.open(img_path).convert("RGB")
        img_array = np.array(img)
        
        faces = detector.detect_faces(img_array)
        assert len(faces) > 0
        box = faces[0]['box']
        crop_array = prediction_service.get_crop(img_array, box, margin=0.20)
        
        x_official = tf.image.resize(crop_array, [224, 224], method="bilinear", antialias=False).numpy()
        x_official = np.expand_dims(x_official, axis=0)
        x_official = tf.keras.applications.vgg16.preprocess_input(x_official)
        
        preds_official = official_model.predict(x_official, verbose=0)[0]
        probs_a = {class_order[i]: float(preds_official[i]) for i in range(4)}
        argmax_a = max(probs_a, key=probs_a.get)
        
        # --- B. PREDICTION SERVICE ---
        with open(img_path, "rb") as f:
            img_bytes = f.read()
            
        res_b_det = prediction_service.detect_face_sam_v2(img_bytes)
        token_b = res_b_det["crop_token"]
        res_b_pred = prediction_service.predict_sam_v2_from_token(token_b)
        probs_b = res_b_pred["probabilities"]
        argmax_b = res_b_pred["predicted_class"]
        
        # --- C. HTTP ENDPOINT ---
        with open(img_path, "rb") as f:
            files = {"image": (img_path.name, f, "image/jpeg")}
            res_c_det_req = client.post("/api/predict/sam_v2_face_crop/detect-face", files=files)
            
        res_c_det = res_c_det_req.json()
        token_c = res_c_det["crop_token"]
        
        res_c_pred_req = client.post("/api/predict/sam_v2_face_crop/predict", json={"crop_token": token_c})
        res_c_pred = res_c_pred_req.json()
        
        probs_c = res_c_pred["probabilities"]
        argmax_c = res_c_pred["predicted_class"]
        
        # --- COMPARE ---
        diffs = []
        for c in class_order:
            diffs.append(abs(probs_a[c] - probs_b[c]))
            diffs.append(abs(probs_a[c] - probs_c[c]))
            diffs.append(abs(probs_b[c] - probs_c[c]))
            
        local_max_diff = max(diffs)
        max_diff = max(max_diff, local_max_diff)
        
        match = (argmax_a == argmax_b == argmax_c)
        if match:
            matches += 1
            
        results.append({
            "image": img_path.name,
            "real_class": class_name,
            "argmax_official": argmax_a,
            "argmax_service": argmax_b,
            "argmax_endpoint": argmax_c,
            "probs_official": probs_a,
            "probs_service": probs_b,
            "probs_endpoint": probs_c,
            "max_diff": local_max_diff,
            "match": match
        })
            
    passed = (matches == total_images) and (max_diff < 1e-4) and (total_images == 64)
    
    audit_data = {
        "status": "passed" if passed else "failed",
        "total_images": total_images,
        "matches": matches,
        "max_diff": max_diff,
        "match_percentage": (matches / total_images) * 100 if total_images > 0 else 0,
        "criteria": {
            "all_argmax_match": matches == total_images,
            "diff_under_1e_4": max_diff < 1e-4,
            "images_count_64": total_images == 64
        },
        "details": results
    }
    
    with open(audit_dir / "audit_results.json", "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2, ensure_ascii=False)
        
    print(f"Regression Test {'PASSED' if passed else 'FAILED'}")
    print(f"Matches: {matches}/{total_images}")
    print(f"Max Diff: {max_diff}")
    
    # Update registry based on result
    registry_path = base_dir / "deployment/webapp/config/models_registry.json"
    with open(registry_path, "r", encoding="utf-8") as f:
        registry = json.load(f)
        
    registry["sam_v2_face_crop"]["inference_audit_status"] = "passed" if passed else "failed"
    registry["sam_v2_face_crop"]["inference_available"] = passed
    if not passed:
        registry["sam_v2_face_crop"]["inference_disabled_reason"] = "La WebApp no reprodujo exactamente el pipeline oficial de S.A.M. v2."
        
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)
        
if __name__ == "__main__":
    main()
