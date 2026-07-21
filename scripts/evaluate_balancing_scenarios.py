import pandas as pd
import numpy as np
import time
import json
import joblib
import sys
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.preprocessing import StandardScaler, Normalizer
from imblearn.over_sampling import RandomOverSampler
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold

def get_metrics(y_true, y_pred, fit_time=0.0, inf_time=0.0, model_size=0):
    recalls = recall_score(y_true, y_pred, average=None)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "recall_min": float(np.min(recalls)),
        "recall_max": float(np.max(recalls)),
        "recall_diff": float(np.max(recalls) - np.min(recalls)),
        "recall_per_class": [float(r) for r in recalls],
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "pred_distribution": pd.Series(y_pred).value_counts().to_dict(),
        "train_time": fit_time,
        "inference_time": inf_time,
        "model_size": model_size
    }

def main():
    base_dir = Path(".")
    models_dir = base_dir / "models" / "experiments" / "balancing"
    results_dir = base_dir / "results" / "experiments" / "balancing"
    
    # Load original datasets for Train and Val
    hog_orig = pd.read_csv("data/features/features_hog.csv")
    lbp_orig = pd.read_csv("data/features/features_lbp.csv")
    split_df = pd.read_csv("data/metadata/split.csv")
    
    # Merge splits and classes
    hog_orig = pd.merge(hog_orig, split_df[["image_id", "split", "class_id"]], on="image_id")
    lbp_orig = pd.merge(lbp_orig, split_df[["image_id", "split", "class_id"]], on="image_id")
    
    drop_cols = ["image_id", "clase", "label", "time_ms", "split", "class_id"]
    
    X_train_hog_orig = hog_orig[hog_orig["split"] == "train"].drop(columns=drop_cols).values
    y_train_orig = hog_orig[hog_orig["split"] == "train"]["class_id"].values
    
    X_train_lbp_orig = lbp_orig[lbp_orig["split"] == "train"].drop(columns=drop_cols).values
    
    X_val_hog = hog_orig[hog_orig["split"] == "validation"].drop(columns=drop_cols).values
    y_val = hog_orig[hog_orig["split"] == "validation"]["class_id"].values
    X_val_lbp = lbp_orig[lbp_orig["split"] == "validation"].drop(columns=drop_cols).values
    
    results = {}

    def evaluate_model(model_name, scenario_name, model, X_train, y_train, X_train_orig_features, X_val_features, is_pretrained=False):
        key = f"{model_name}_{scenario_name}"
        print(f"Evaluating {key}...")
        
        fit_time = 0.0
        if not is_pretrained:
            t0 = time.time()
            model.fit(X_train, y_train)
            fit_time = time.time() - t0
            joblib.dump(model, models_dir / f"{key}.joblib")
            model_size = (models_dir / f"{key}.joblib").stat().st_size
        else:
            model_size = (base_dir / "models/classical/optimized/finalists" / f"{'random_forest' if 'rf' in model_name else 'svm'}_finalist.joblib").stat().st_size
        
        # Train metric
        t0 = time.time()
        y_train_pred = model.predict(X_train)
        train_inf = time.time() - t0
        
        # Train orig metric
        y_train_orig_pred = model.predict(X_train_orig_features)
        
        # Val metric
        t0 = time.time()
        y_val_pred = model.predict(X_val_features)
        val_inf = time.time() - t0
        
        res = {
            "train_set": get_metrics(y_train, y_train_pred, fit_time, train_inf, model_size),
            "train_orig": get_metrics(y_train_orig, y_train_orig_pred),
            "val": get_metrics(y_val, y_val_pred, 0, val_inf, model_size)
        }
        res["gap_val_train_orig"] = res["train_orig"]["f1_macro"] - res["val"]["f1_macro"]
        return res

    # ------------------ SCENARIO A: Historical ------------------
    sys.path.append("src/machine/classical_optimization")
    
    svm_hist = joblib.load("models/classical/optimized/finalists/svm_finalist.joblib")
    rf_hist = joblib.load("models/classical/optimized/finalists/random_forest_finalist.joblib")
    
    results["A_historical_lbp_svm"] = evaluate_model("lbp_svm", "A_hist", svm_hist, X_train_lbp_orig, y_train_orig, X_train_lbp_orig, X_val_lbp, is_pretrained=True)
    results["A_historical_hog_rf"] = evaluate_model("hog_rf", "A_hist", rf_hist, X_train_hog_orig, y_train_orig, X_train_hog_orig, X_val_hog, is_pretrained=True)
    
    # ------------------ SCENARIO B: Control Original ------------------
    svm_control = Pipeline([
        ('norm', Normalizer()),
        ('scaler', StandardScaler()),
        ('classifier', SVC(C=0.01, kernel='linear', probability=False, random_state=42, tol=0.0001))
    ])
    rf_control = Pipeline([
        ('var_thresh', VarianceThreshold(threshold=0.0)),
        ('selector', SelectKBest(k=512, score_func=f_classif)),
        ('classifier', RandomForestClassifier(criterion='log_loss', max_features=0.25, n_estimators=200, random_state=42))
    ])
    
    results["B_control_lbp_svm"] = evaluate_model("lbp_svm", "B_control", svm_control, X_train_lbp_orig, y_train_orig, X_train_lbp_orig, X_val_lbp)
    results["B_control_hog_rf"] = evaluate_model("hog_rf", "B_control", rf_control, X_train_hog_orig, y_train_orig, X_train_hog_orig, X_val_hog)
    
    # ------------------ SCENARIO C: Undersampling ------------------
    for seed in [42, 52, 62]:
        us_df = pd.read_csv(f"data/experiments/balancing/undersampling/undersampling_seed_{seed}.csv")
        us_hog = pd.merge(hog_orig, us_df[["image_id"]], on="image_id")
        us_lbp = pd.merge(lbp_orig, us_df[["image_id"]], on="image_id")
        
        X_train_us_hog = us_hog.drop(columns=drop_cols).values
        y_train_us = us_hog["class_id"].values
        X_train_us_lbp = us_lbp.drop(columns=drop_cols).values
        
        svm_us = Pipeline([('norm', Normalizer()), ('scaler', StandardScaler()), ('classifier', SVC(C=0.01, kernel='linear', random_state=42, tol=0.0001))])
        rf_us = Pipeline([('var_thresh', VarianceThreshold()), ('selector', SelectKBest(k=512)), ('classifier', RandomForestClassifier(criterion='log_loss', max_features=0.25, n_estimators=200, random_state=42))])
        
        results[f"C_undersampling_seed_{seed}_lbp_svm"] = evaluate_model("lbp_svm", f"C_us_{seed}", svm_us, X_train_us_lbp, y_train_us, X_train_lbp_orig, X_val_lbp)
        results[f"C_undersampling_seed_{seed}_hog_rf"] = evaluate_model("hog_rf", f"C_us_{seed}", rf_us, X_train_us_hog, y_train_us, X_train_hog_orig, X_val_hog)

    # ------------------ SCENARIO D: Oversampling ------------------
    for seed in [42, 52, 62]:
        os_hog = pd.read_csv(f"data/experiments/balancing/features/oversampling/features_hog_augmented_seed_{seed}.csv", low_memory=False)
        os_lbp = pd.read_csv(f"data/experiments/balancing/features/oversampling/features_lbp_augmented_seed_{seed}.csv", low_memory=False)
        
        class_map = {"Afro-ecuadorians": 0, "European descendants": 1, "Indigenous": 2, "Mestizos": 3}
        
        X_train_os_hog = os_hog.drop(columns=["image_id", "clase", "label", "time_ms"]).values
        y_train_os = os_hog["clase"].values
        y_train_os = np.array([class_map[y] if y in class_map else int(y) for y in y_train_os], dtype=int)
        
        X_train_os_lbp = os_lbp.drop(columns=["image_id", "clase", "label", "time_ms"]).values
        
        svm_os = Pipeline([('norm', Normalizer()), ('scaler', StandardScaler()), ('classifier', SVC(C=0.01, kernel='linear', random_state=42, tol=0.0001))])
        rf_os = Pipeline([('var_thresh', VarianceThreshold()), ('selector', SelectKBest(k=512)), ('classifier', RandomForestClassifier(criterion='log_loss', max_features=0.25, n_estimators=200, random_state=42))])
        
        results[f"D_oversampling_seed_{seed}_lbp_svm"] = evaluate_model("lbp_svm", f"D_os_{seed}", svm_os, X_train_os_lbp, y_train_os, X_train_lbp_orig, X_val_lbp)
        results[f"D_oversampling_seed_{seed}_hog_rf"] = evaluate_model("hog_rf", f"D_os_{seed}", rf_os, X_train_os_hog, y_train_os, X_train_hog_orig, X_val_hog)

    with open(results_dir / "evaluation_results.json", "w") as f:
        json.dump(results, f, indent=4)
    print("Evaluation finished.")

if __name__ == "__main__":
    main()
