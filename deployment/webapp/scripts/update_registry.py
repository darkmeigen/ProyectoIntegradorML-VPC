import json
import os
import sys
import shutil
import datetime
from models_registry_validator import validate_registry

def main():
    registry_path = "deployment/webapp/config/models_registry.json"
    backup_dir = "deployment/webapp/audits/model_registry_backup"
    
    if not os.path.exists(registry_path):
        print(f"Registry not found at {registry_path}")
        sys.exit(1)
        
    os.makedirs(backup_dir, exist_ok=True)
    
    # Load current
    with open(registry_path, "r", encoding="utf-8") as f:
        registry = json.load(f)
        
    # Backup
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = f"{backup_dir}/models_registry_backup_{timestamp}.json"
    shutil.copy2(registry_path, backup_path)
    print(f"Backed up to {backup_path}")
    
    # Update properties while retaining old ones
    class_order = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
    display_labels = {
        "Afro-ecuadorians": "Afroecuatorianos",
        "European descendants": "Descendientes europeos",
        "Indigenous": "Indígenas",
        "Mestizos": "Mestizos"
    }
    
    # S.A.M. v1
    if "sam_seed_52" in registry:
        m = registry["sam_seed_52"]
        # keep old fields, just add new
        m["model_id"] = "sam_seed_52"
        m["display_group"] = "cnn"
        m["display_order"] = 1
        m["display_name"] = "Red Neuronal 1 — S.A.M. v1"
        m["technical_name"] = "S.A.M. v1"
        m["status"] = "selected"
        m["class_order"] = class_order
        m["display_labels"] = display_labels
        m["preprocessing_id"] = "vgg16"
        m["inference_audit_status"] = "passed"
        m["default_model"] = True
        m["probability_type"] = "softmax"
        m["limitations"] = []
        if "artifact" in m and "artifact_path" not in m:
            m["artifact_path"] = m["artifact"]
        
    # S.A.M. v2
    if "sam_v2_face_crop" in registry:
        m = registry["sam_v2_face_crop"]
        m["model_id"] = "sam_v2_face_crop"
        m["display_group"] = "cnn"
        m["display_order"] = 2
        m["display_name"] = "Red Neuronal 2 — S.A.M. v2 Face Crop"
        m["technical_name"] = "S.A.M. v2 — Face Crop"
        m["status"] = "experiment_not_selected"
        m["class_order"] = class_order
        m["display_labels"] = display_labels
        m["preprocessing_id"] = "sam_v2_pipeline"
        m["inference_audit_status"] = m.get("inference_audit_status", "")
        m["default_model"] = False
        m["probability_type"] = "softmax"
        m["limitations"] = []
        if "artifact" in m and "artifact_path" not in m:
            m["artifact_path"] = m["artifact"]
        
    # MobileNetV2 Friend
    registry["mobilenetv2_friend_corrected"] = {
        "model_id": "mobilenetv2_friend_corrected",
        "display_group": "cnn",
        "display_order": 3,
        "display_name": "Red Neuronal 3 — MobileNetV2 Friend",
        "technical_name": "MobileNetV2 Friend — Corrected",
        "status": "experiment_not_selected",
        "artifact_path": "models/cnn/experiments/mobilenetv2_friend/seed_42/best_model.keras",
        "class_order": class_order,
        "display_labels": display_labels,
        "preprocessing_id": "mobilenet_v2",
        "analysis_available": True,
        "inference_available": False,
        "inference_audit_status": "",
        "default_model": False,
        "probability_type": "softmax",
        "limitations": [],
        "variant": "corrected",
        "family": "cnn"
    }
    
    # Classic models (HOG+RF and LBP+SVM)
    if "rf_hog_optimized" in registry:
        m = registry["rf_hog_optimized"]
        m["model_id"] = "rf_hog_optimized"
        m["display_group"] = "classical"
        m["display_order"] = 1
        m["display_name"] = "HOG + Random Forest (Optimizado)"
        m["technical_name"] = "HOG + Random Forest"
        m["status"] = "experiment_not_selected"
        m["class_order"] = class_order
        m["display_labels"] = display_labels
        m["preprocessing_id"] = "hog_pipeline"
        m["inference_audit_status"] = ""
        m["default_model"] = False
        m["probability_type"] = "predict_proba"
        m["limitations"] = []
        if "artifact" in m and "artifact_path" not in m:
            m["artifact_path"] = m["artifact"]
        
    if "svm_lbp_optimized" in registry:
        m = registry["svm_lbp_optimized"]
        m["model_id"] = "svm_lbp_optimized"
        m["display_group"] = "classical"
        m["display_order"] = 2
        m["display_name"] = "Spatial LBP + SVM (Optimizado)"
        m["technical_name"] = "Spatial LBP + SVM"
        m["status"] = "experiment_not_selected"
        m["class_order"] = class_order
        m["display_labels"] = display_labels
        m["preprocessing_id"] = "lbp_pipeline"
        m["inference_audit_status"] = ""
        m["default_model"] = False
        m["probability_type"] = "decision_function"
        m["limitations"] = []
        if "artifact" in m and "artifact_path" not in m:
            m["artifact_path"] = m["artifact"]
        
    # Other classic models
    order_idx = 3
    for k, m in registry.items():
        if "model_id" not in m:
            m["model_id"] = k
            m["display_group"] = "classical" if m.get("family") == "classical" else "other"
            m["display_order"] = order_idx
            order_idx += 1
            m["display_name"] = m.get("name", k)
            m["technical_name"] = m.get("name", k)
            m["status"] = "experiment_not_selected"
            m["class_order"] = class_order
            m["display_labels"] = display_labels
            m["preprocessing_id"] = ""
            m["inference_audit_status"] = ""
            m["default_model"] = False
            m["probability_type"] = "unknown"
            m["limitations"] = []
            if "artifact" in m and "artifact_path" not in m:
                m["artifact_path"] = m["artifact"]

    # Write atomically
    temp_path = registry_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
        
    # Validate
    is_valid, msg = validate_registry(temp_path)
    if is_valid:
        os.replace(temp_path, registry_path)
        print("Registry updated successfully.")
    else:
        os.remove(temp_path)
        print(f"Update aborted due to validation failure: {msg}")
        sys.exit(1)

if __name__ == "__main__":
    main()
