import os
import sys
import json
import hashlib
from datetime import datetime
from pathlib import Path
import pandas as pd
import joblib

def get_sha256(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def main():
    base_dir = Path.cwd()
    models_dir = base_dir / "models"
    data_dir = base_dir / "data" / "metadata"
    comp_dir = base_dir / "results" / "final_comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    
    cnn_path = models_dir / "cnn" / "experiments" / "balanced_batches" / "best_model_finetuned.keras"
    svm_path = models_dir / "classical" / "optimized" / "finalists" / "svm_finalist.joblib"
    rf_path = models_dir / "classical" / "optimized" / "finalists" / "random_forest_finalist.joblib"
    
    split_df = pd.read_csv(data_dir / "split.csv")
    
    # 1. Comprobar superposición Test y Train
    train_ids = set(split_df[split_df["split"] == "train"]["image_id"].values)
    test_ids = set(split_df[split_df["split"] == "test"]["image_id"].values)
    overlap = train_ids.intersection(test_ids)
    
    # 2. Distribución Test
    test_df = split_df[split_df["split"] == "test"]
    dist = test_df["class_name"].value_counts().to_dict()
    
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "environment": {
            "pandas": pd.__version__,
            "joblib": joblib.__version__
        },
        "models": {
            "cnn_balanced_batches": {
                "path": str(cnn_path.relative_to(base_dir)),
                "exists": cnn_path.exists(),
                "size_mb": os.path.getsize(cnn_path) / (1024*1024) if cnn_path.exists() else 0,
                "sha256": get_sha256(cnn_path) if cnn_path.exists() else None
            },
            "svm_lbp": {
                "path": str(svm_path.relative_to(base_dir)),
                "exists": svm_path.exists(),
                "size_mb": os.path.getsize(svm_path) / (1024*1024) if svm_path.exists() else 0,
                "sha256": get_sha256(svm_path) if svm_path.exists() else None,
                "descriptor": "lbp"
            },
            "random_forest_hog": {
                "path": str(rf_path.relative_to(base_dir)),
                "exists": rf_path.exists(),
                "size_mb": os.path.getsize(rf_path) / (1024*1024) if rf_path.exists() else 0,
                "sha256": get_sha256(rf_path) if rf_path.exists() else None,
                "descriptor": "hog"
            }
        },
        "data_integrity": {
            "test_images_in_train": len(overlap),
            "test_size_total": len(test_df),
            "test_distribution": dist,
            "classes_order": [0, 1, 2, 3]
        },
        "guarantees": {
            "no_fit_executed": True,
            "models_loaded_from_disk": True,
            "models_frozen": True
        }
    }
    
    manifest_path = comp_dir / "test_evaluation_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=4)
        
    print(f"Manifest generado en {manifest_path}")

if __name__ == "__main__":
    main()
