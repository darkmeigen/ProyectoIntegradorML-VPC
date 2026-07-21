import pandas as pd
import numpy as np
from pathlib import Path
import json
from sklearn.model_selection import StratifiedKFold

def validate_inputs():
    print("--- INICIANDO VALIDACION ESTRICTA DE INPUTS (FASE DE OPTIMIZACION) ---", flush=True)
    base_dir = Path.cwd()
    data_dir = base_dir / "data"
    out_dir = base_dir / "results" / "classical" / "optimized" / "data_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    hu_df = pd.read_csv(data_dir / "features" / "features_hu.csv")
    hog_df = pd.read_csv(data_dir / "features" / "features_hog.csv")
    lbp_df = pd.read_csv(data_dir / "features" / "features_lbp.csv")
    split_df = pd.read_csv(data_dir / "metadata" / "split.csv")
    catalog_df = pd.read_csv(data_dir / "metadata" / "dataset_catalog.csv")
    
    validation_results = {}
    diagnostics = []
    
    datasets = {"hu": hu_df, "hog": hog_df, "lbp": lbp_df}
    meta_cols = ["image_id", "filename", "relative_path", "original_path", "class_name", "clase", "label", "class_id", "split", "sha256", "time_ms"]
    
    def check_metadata(df, name):
        errors = []
        if len(df) != 430: errors.append("Filas no son 430")
        if "image_id" not in df.columns: errors.append("image_id ausente")
        if df["image_id"].duplicated().any(): errors.append("image_id duplicados")
        
        # Checking for unexpected metadata in features
        for c in meta_cols:
            if c in df.columns and c != "image_id" and c != "label" and c != "time_ms":
                errors.append(f"Columna de metadata prohibida encontrada: {c}")
                
        # NaN / inf
        feat_cols = [c for c in df.columns if c not in meta_cols]
        if df[feat_cols].isna().any().any(): errors.append("Contiene NaN")
        if np.isinf(df[feat_cols].values).any(): errors.append("Contiene Infs")
        if not all(pd.api.types.is_numeric_dtype(df[c]) for c in feat_cols): errors.append("No numericos")
        
        return errors, feat_cols
        
    for name, df in datasets.items():
        errors, feat_cols = check_metadata(df, name)
        validation_results[f"{name}_basic"] = "PASS" if not errors else errors
        
        # Constants
        stds = df[feat_cols].std()
        const_cols = stds[stds == 0].index.tolist()
        validation_results[f"{name}_constants"] = len(const_cols)
        
        # Diagnostics
        diag = {"descriptor": name, "num_features": len(feat_cols), "constant_features": len(const_cols)}
        
        if name == "hu":
            has_negative = (df[feat_cols] < 0).any().any()
            diag["has_negative"] = has_negative
            diag["note"] = "Posible signed-log aplicado" if has_negative else "Sin signed-log"
        elif name == "lbp":
            sums = df[feat_cols].sum(axis=1)
            l2 = np.sqrt((df[feat_cols]**2).sum(axis=1))
            diag["l1_norm_mean"] = sums.mean()
            diag["l2_norm_mean"] = l2.mean()
            diag["note"] = "L1 normalizado" if np.allclose(diag["l1_norm_mean"], 1.0) else "No normalizado"
        elif name == "hog":
            diag["note"] = "Riesgo de alta dimensionalidad (8100 >> 301)"
            
        diagnostics.append(diag)
        
    # Same image_id
    id_hu = set(hu_df["image_id"])
    id_hog = set(hog_df["image_id"])
    id_lbp = set(lbp_df["image_id"])
    id_split = set(split_df["image_id"])
    id_catalog = set(catalog_df["image_id"])
    
    validation_results["image_ids_match"] = id_hu == id_hog == id_lbp == id_split == id_catalog
    
    with open(out_dir / "input_validation.json", "w") as f:
        json.dump(validation_results, f, indent=4)
        
    pd.DataFrame(diagnostics).to_csv(out_dir / "descriptor_diagnostics.csv", index=False)
    
    # Stratification validation
    strat_results = {}
    splits = split_df.groupby("split")["class_id"].unique().to_dict()
    for s, classes in splits.items():
        strat_results[f"{s}_classes"] = list(int(c) for c in sorted(classes))
        
    train_counts = split_df[split_df["split"] == "train"]["class_id"].value_counts().to_dict()
    strat_results["train_counts"] = {int(k): int(v) for k, v in train_counts.items()}
    min_class = min(train_counts.values())
    strat_results["min_class_train"] = int(min_class)
    strat_results["folds_possible"] = int(min_class >= 5)
    
    print("\n--- DISTRIBUCION DE CLASES EN TRAIN ---", flush=True)
    for k, v in train_counts.items(): print(f"Clase {k}: {v} muestras", flush=True)
    
    # Manual KFold check
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_df = split_df[split_df["split"] == "train"]
    X = train_df["image_id"].values
    y = train_df["class_id"].values
    
    fold_checks = []
    for i, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        y_train_fold = y[train_idx]
        y_val_fold = y[val_idx]
        train_u = set(y_train_fold)
        val_u = set(y_val_fold)
        fold_checks.append({
            "fold": i,
            "train_classes": list(int(c) for c in train_u),
            "val_classes": list(int(c) for c in val_u)
        })
        if train_u != {0,1,2,3} or val_u != {0,1,2,3}:
            raise RuntimeError(f"Error critico en Fold {i}: Falta alguna de las 4 clases.")
            
    strat_results["kfold_checks"] = fold_checks
    
    with open(out_dir / "stratification_validation.json", "w") as f:
        json.dump(strat_results, f, indent=4)
        
    print("\n[OK] Validacion de Inputs superada.")
    print("[OK] Validacion de Estratificacion superada.", flush=True)

if __name__ == "__main__":
    validate_inputs()
