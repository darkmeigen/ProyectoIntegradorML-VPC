import json
import joblib
import pandas as pd
from pathlib import Path
import os
import sys

sys.path.append(os.path.abspath("src/machine/classical_optimization"))
from data_loader import load_data, get_X_y
from metrics import evaluate_model

def main():
    base_dir = Path.cwd()
    models_dir = base_dir / "models" / "classical" / "optimized" / "finalists"
    res_dir = base_dir / "results" / "classical" / "optimized"
    comp_dir = res_dir / "comparisons"
    
    svm_path = models_dir / "svm_finalist.joblib"
    rf_path = models_dir / "random_forest_finalist.joblib"
    
    svm_model = joblib.load(svm_path)
    rf_model = joblib.load(rf_path)
    
    # 3. Validación de modelos
    # SVM
    print("=== SVM ===")
    print("Estimador final:", type(svm_model.named_steps["classifier"]))
    train_df, val_df, _ = load_data("lbp")
    X_val, y_val = get_X_y(val_df)
    m_dict, _, y_pred = evaluate_model(svm_model, X_val, y_val)
    print("SVM F1 macro recalculado:", m_dict["f1_macro"])
    
    # RF
    print("\n=== Random Forest ===")
    print("Estimador final:", type(rf_model.named_steps["classifier"]))
    train_df, val_df, _ = load_data("hog")
    X_val, y_val = get_X_y(val_df)
    m_dict, _, y_pred = evaluate_model(rf_model, X_val, y_val)
    print("RF F1 macro recalculado:", m_dict["f1_macro"])
    
    print("\nAuditoria de modelos finalizada exitosamente.", flush=True)

if __name__ == "__main__":
    main()
