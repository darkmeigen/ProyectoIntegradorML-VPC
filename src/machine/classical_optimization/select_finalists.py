import os
import sys
import json
import shutil
import pandas as pd
from pathlib import Path

def main():
    base_dir = Path.cwd()
    comp_file = base_dir / "results" / "classical" / "optimized" / "comparisons" / "six_optimized_models.csv"
    
    if not comp_file.exists():
        print("[ERROR] No se ha generado la comparacion de los 6 modelos.", flush=True)
        sys.exit(1)
        
    df = pd.read_csv(comp_file)
    if len(df) < 6:
        print("[WARNING] Faltan modelos por completar. No se puede seleccionar a los finalistas de forma concluyente.", flush=True)
    
    # Sort by criteria
    df = df.sort_values(
        by=[
            "validation_f1_macro",
            "validation_balanced_accuracy",
            "minimum_class_recall",
            "recall_difference",
            "cv_std_f1_macro",
            "training_time_seconds"
        ],
        ascending=[False, False, False, True, True, True]
    )
    
    # Select finalists
    svm_finalist = df[df["classifier"] == "svm"].iloc[0] if len(df[df["classifier"] == "svm"]) > 0 else None
    rf_finalist = df[df["classifier"] == "random_forest"].iloc[0] if len(df[df["classifier"] == "random_forest"]) > 0 else None
    
    out_dir = base_dir / "models" / "classical" / "optimized" / "finalists"
    res_dir = base_dir / "results" / "classical" / "optimized" / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    finalists_data = {}
    
    if svm_finalist is not None:
        src = base_dir / "models" / "classical" / "optimized" / "svm" / svm_finalist["descriptor"] / "best_pipeline.joblib"
        dst = out_dir / "svm_finalist.joblib"
        shutil.copy2(src, dst)
        finalists_data["svm"] = svm_finalist.to_dict()
        print(f"[OK] SVM Finalista: {svm_finalist['descriptor']} (F1: {svm_finalist['validation_f1_macro']:.4f})", flush=True)
        
    if rf_finalist is not None:
        src = base_dir / "models" / "classical" / "optimized" / "random_forest" / rf_finalist["descriptor"] / "best_pipeline.joblib"
        dst = out_dir / "random_forest_finalist.joblib"
        shutil.copy2(src, dst)
        finalists_data["random_forest"] = rf_finalist.to_dict()
        print(f"[OK] Random Forest Finalista: {rf_finalist['descriptor']} (F1: {rf_finalist['validation_f1_macro']:.4f})", flush=True)
        
    with open(res_dir / "two_finalists.json", "w") as f:
        json.dump(finalists_data, f, indent=4)
        
    df_f = pd.DataFrame([f for f in [svm_finalist, rf_finalist] if f is not None])
    df_f.to_csv(res_dir / "two_finalists_validation.csv", index=False)
    
if __name__ == "__main__":
    main()
