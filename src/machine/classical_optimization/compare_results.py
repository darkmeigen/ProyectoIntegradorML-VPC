import os
import sys
import json
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    base_dir = Path.cwd()
    opt_dir = base_dir / "results" / "classical" / "optimized"
    models_dir = base_dir / "models" / "classical" / "optimized"
    out_dir = opt_dir / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Consolidar 6 modelos optimizados
    combinations = [
        ("hu", "svm"), ("hog", "svm"), ("lbp", "svm"),
        ("hu", "random_forest"), ("hog", "random_forest"), ("lbp", "random_forest")
    ]
    
    rows = []
    for desc, clf in combinations:
        meta_path = models_dir / clf / desc / "metadata.json"
        metr_path = opt_dir / "validation" / f"{desc}_{clf}_metrics.json"
        class_metr_path = opt_dir / "validation" / f"{desc}_{clf}_class_metrics.csv"
        
        if meta_path.exists() and metr_path.exists():
            with open(meta_path, "r") as f: meta = json.load(f)
            with open(metr_path, "r") as f: metr = json.load(f)
            
            c_metrics = metr["class_metrics"]
            recalls = [float(c["recall_sensitivity"]) for c in c_metrics.values()]
            min_rec = min(recalls)
            max_rec = max(recalls)
            
            rows.append({
                "descriptor": desc,
                "classifier": clf,
                "best_cv_f1_macro": meta["best_cv_score"],
                "cv_std_f1_macro": meta["stability"]["f1_macro_std"],
                "validation_accuracy": metr["accuracy"],
                "validation_balanced_accuracy": metr["balanced_accuracy"],
                "validation_f1_macro": metr["f1_macro"],
                "minimum_class_recall": min_rec,
                "recall_difference": max_rec - min_rec,
                "training_time_seconds": meta["search_time"],
                "model_size_mb": meta["model_size_mb"]
            })
            
    df_opt = pd.DataFrame(rows)
    df_opt.to_csv(out_dir / "six_optimized_models.csv", index=False)
    
    # Baseline
    baseline_path = base_dir / "results" / "classical" / "baseline" / "all_12_baseline_results.csv"
    if baseline_path.exists():
        df_base = pd.read_csv(baseline_path)
        # Comparacion solo de las 6 combinaciones
        df_base["phase"] = "baseline"
        df_opt["phase"] = "optimized"
        
        # Merge
        merged = pd.concat([df_base, df_opt], ignore_index=True)
        merged.to_csv(out_dir / "baseline_vs_optimized.csv", index=False)
        
        print(f"Comparativas generadas en {out_dir}", flush=True)
    else:
        print("[WARNING] No se encontro baseline para comparar.", flush=True)

if __name__ == "__main__":
    main()
