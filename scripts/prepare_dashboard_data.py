import os
import json
import pandas as pd
from pathlib import Path

def main():
    base_dir = Path.cwd()
    res_dir = base_dir / "results"
    out_dir = res_dir / "final_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Paths to metrics
    cnn_test = res_dir / "cnn" / "experiments" / "balanced_batches" / "test" / "cnn_balanced_batches_test_metrics.json"
    svm_test = res_dir / "classical" / "final_test" / "svm_lbp_test_metrics.json"
    rf_test = res_dir / "classical" / "final_test" / "random_forest_hog_test_metrics.json"
    
    dashboard_data = {
        "status": "Experimentación finalizada; pendiente dashboard, informe y presentación",
        "models": []
    }
    
    # CNN
    if cnn_test.exists():
        with open(cnn_test, "r") as f: c_test = json.load(f)
        dashboard_data["models"].append({
            "name": "CNN Balanced Batches",
            "family": "Deep Learning",
            "accuracy": c_test["accuracy"],
            "balanced_accuracy": c_test["balanced_accuracy"],
            "f1_macro": c_test["f1_macro"],
            "minimum_recall": c_test["recall_min"],
            "inference_time_s": c_test["inference_time_total"],
            "model_size_mb": c_test["model_size_mb"]
        })
        
    # HOG + Random Forest
    if rf_test.exists():
        with open(rf_test, "r") as f: r_test = json.load(f)
        dashboard_data["models"].append({
            "name": "HOG + Random Forest",
            "family": "Classical ML",
            "accuracy": r_test["accuracy"],
            "balanced_accuracy": r_test["balanced_accuracy"],
            "f1_macro": r_test["f1_macro"],
            "minimum_recall": r_test["recall_min"],
            "inference_time_s": r_test["inference_time_total"],
            "model_size_mb": r_test["model_size_mb"]
        })

    # LBP + SVM
    if svm_test.exists():
        with open(svm_test, "r") as f: s_test = json.load(f)
        dashboard_data["models"].append({
            "name": "LBP + SVM",
            "family": "Classical ML",
            "accuracy": s_test["accuracy"],
            "balanced_accuracy": s_test["balanced_accuracy"],
            "f1_macro": s_test["f1_macro"],
            "minimum_recall": s_test["recall_min"],
            "inference_time_s": s_test["inference_time_total"],
            "model_size_mb": s_test["model_size_mb"]
        })
        
    with open(out_dir / "dashboard_data.json", "w") as f:
        json.dump(dashboard_data, f, indent=4)
        
    print(f"Datos del dashboard generados en: {out_dir / 'dashboard_data.json'}")

if __name__ == "__main__":
    main()
