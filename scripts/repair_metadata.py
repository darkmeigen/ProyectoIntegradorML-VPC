import os
import json
import pandas as pd
from pathlib import Path

def main():
    base_dir = Path.cwd()
    models_dir = base_dir / "models" / "classical" / "optimized"
    res_dir = base_dir / "results" / "classical" / "optimized"
    
    combinations = [
        ("hu", "svm"), ("hog", "svm"), ("lbp", "svm"),
        ("hu", "random_forest"), ("hog", "random_forest"), ("lbp", "random_forest")
    ]
    
    for desc, clf in combinations:
        print(f"Reparando metadata para {desc} + {clf}...")
        model_dir = models_dir / clf / desc
        prefix = f"{desc}_{clf}"
        
        # Paths
        cv_res_path = res_dir / "cross_validation" / f"{prefix}_cv_results.csv"
        stab_path = res_dir / "stability" / f"{prefix}_stability.csv"
        pipeline_path = model_dir / "best_pipeline.joblib"
        
        if not (cv_res_path.exists() and stab_path.exists() and pipeline_path.exists()):
            print(f"  Faltan archivos para {prefix}, ignorando.")
            continue
            
        cv_df = pd.read_csv(cv_res_path)
        stab_df = pd.read_csv(stab_path)
        
        # Get best row
        best_idx = cv_df["rank_test_f1_macro"].argmin()
        best_row = cv_df.iloc[best_idx]
        
        best_cv_score = best_row["mean_test_f1_macro"]
        
        # Best params
        params_col = best_row["params"]
        # params_col is a string of dictionary
        try:
            import ast
            best_params = ast.literal_eval(params_col)
        except:
            best_params = {"params": str(params_col)}
            
        # Clean params (no objects)
        clean_params = {k: str(v) for k, v in best_params.items()}
        
        # Search time (rough approx: mean fit + mean score * 100 fits)
        search_time = (best_row["mean_fit_time"] + best_row["mean_score_time"]) * 100
        
        # Model size
        model_size_mb = os.path.getsize(pipeline_path) / (1024*1024)
        
        metadata = {
            "descriptor": desc,
            "classifier": clf,
            "best_cv_score": float(best_cv_score),
            "best_params": clean_params,
            "search_time": float(search_time),
            "model_size_mb": float(model_size_mb),
            "stability": {
                "f1_macro_mean": float(stab_df["test_f1_macro"].mean()),
                "f1_macro_std": float(stab_df["test_f1_macro"].std()),
                "f1_macro_min": float(stab_df["test_f1_macro"].min()),
                "f1_macro_max": float(stab_df["test_f1_macro"].max()),
                "balanced_accuracy_mean": float(stab_df["test_balanced_accuracy"].mean()),
                "accuracy_mean": float(stab_df["test_accuracy"].mean())
            }
        }
        
        with open(model_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)
            
        print(f"  Metadata guardado exitosamente: {model_dir / 'metadata.json'}")

if __name__ == "__main__":
    main()
