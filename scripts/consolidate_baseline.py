import os
import sys
import json
import pandas as pd
from pathlib import Path

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    results_dir = base_dir / "results" / "classical" / "validation"
    out_dir = base_dir / "results" / "classical" / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    models = [
        ("hu", "random_forest"), ("hu", "svm"), ("hu", "decision_tree"), ("hu", "mlp"),
        ("lbp", "random_forest"), ("lbp", "svm"), ("lbp", "decision_tree"), ("lbp", "mlp"),
        ("hog", "svm"), ("hog", "decision_tree")
    ]
    
    rows = []
    
    for desc, clf in models:
        res_folder = results_dir / f"{desc}_{clf}"
        metrics_path = res_folder / "validation_metrics.json"
        metadata_path = res_folder / "metadata.json"
        class_metrics_path = res_folder / "validation_class_metrics.csv"
        cv_path = res_folder / "cv_results.csv"
        
        if metrics_path.exists() and metadata_path.exists() and class_metrics_path.exists() and cv_path.exists():
            with open(metrics_path, "r") as f: metrics = json.load(f)
            with open(metadata_path, "r") as f: metadata = json.load(f)
            c_df = pd.read_csv(class_metrics_path)
            cv_df = pd.read_csv(cv_path)
            
            min_recall = c_df["recall_sensitivity"].min()
            max_recall = c_df["recall_sensitivity"].max()
            
            best_idx = cv_df["mean_test_score"].idxmax()
            cv_std = cv_df.loc[best_idx, "std_test_score"]
            
            model_size = os.path.getsize(base_dir / "models" / "classical" / desc / clf / "best_pipeline.joblib") / (1024*1024)
            
            rows.append({
                "descriptor": desc,
                "classifier": clf,
                "best_cv_f1_macro": metadata["best_cv_score"],
                "cv_std": cv_std,
                "validation_accuracy": metrics["accuracy"],
                "validation_balanced_accuracy": metrics["balanced_accuracy"],
                "validation_f1_macro": metrics["f1_macro"],
                "validation_precision_macro": metrics["precision_macro"],
                "validation_recall_macro": metrics["recall_macro"],
                "minimum_class_recall": min_recall,
                "recall_difference": max_recall - min_recall,
                "training_time_seconds": metadata["search_time"],
                "model_size_mb": model_size,
                "best_parameters": json.dumps(metadata["best_params"]),
                "status": "COMPLETED"
            })
            
    # Pendientes
    for clf in ["random_forest", "mlp"]:
        rows.append({
            "descriptor": "hog",
            "classifier": clf,
            "best_cv_f1_macro": None,
            "cv_std": None,
            "validation_accuracy": None,
            "validation_balanced_accuracy": None,
            "validation_f1_macro": None,
            "validation_precision_macro": None,
            "validation_recall_macro": None,
            "minimum_class_recall": None,
            "recall_difference": None,
            "training_time_seconds": None,
            "model_size_mb": None,
            "best_parameters": None,
            "status": "pending_colab_metrics"
        })
        
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_12_baseline_results.csv", index=False)
    print(f"Consolidado guardado en {out_dir / 'all_12_baseline_results.csv'}")

if __name__ == "__main__":
    main()
