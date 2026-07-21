import pandas as pd
import numpy as np
import json
from pathlib import Path
import sys

def main():
    print("--- INICIANDO VALIDACIÓN DE DATASETS DE CARACTERÍSTICAS ---", flush=True)

    base_dir = Path.cwd()
    features_dir = base_dir / "data" / "features"
    metadata_dir = base_dir / "data" / "metadata"
    output_dir = base_dir / "results" / "classical" / "data_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Rutas
    paths = {
        "hu": features_dir / "features_hu.csv",
        "hog": features_dir / "features_hog.csv",
        "lbp": features_dir / "features_lbp.csv",
        "split": metadata_dir / "split.csv",
        "catalog": metadata_dir / "dataset_catalog.csv",
        "mapping": metadata_dir / "class_mapping.json"
    }

    # Verificar existencia
    for name, p in paths.items():
        if not p.exists():
            print(f"[ERROR] Archivo faltante: {p}", flush=True)
            sys.exit(1)

    print("[INFO] Todos los archivos de entrada encontrados.", flush=True)

    # Cargar metadatos
    split_df = pd.read_csv(paths["split"])
    with open(paths["mapping"], "r") as f:
        class_mapping = json.load(f)

    expected_counts = {"hu": 7, "hog": 8100, "lbp": 160}
    meta_cols = ["image_id", "clase", "label", "time_ms"]

    validation_results = {}
    summary_data = []

    # Validar split base
    if len(split_df) != 430:
        print(f"[ERROR] split.csv no tiene 430 filas (encontradas {len(split_df)})", flush=True)
        sys.exit(1)
    
    split_ids = set(split_df["image_id"])

    # Distribución split
    split_dist = split_df["split"].value_counts().to_dict()
    pd.Series(split_dist).to_csv(output_dir / "split_distribution.csv")
    class_dist = split_df["class_id"].value_counts().to_dict()
    pd.Series(class_dist).to_csv(output_dir / "class_distribution.csv")

    for desc in ["hu", "hog", "lbp"]:
        print(f"Validando dataset: {desc.upper()}...", flush=True)
        df = pd.read_csv(paths[desc])
        
        issues = []
        
        # 1. Filas
        if len(df) != 430:
            issues.append(f"Filas incorrectas: {len(df)}")
            
        # 2. image_id presente
        if "image_id" not in df.columns:
            issues.append("Falta columna image_id")
            validation_results[desc] = {"status": "FAILED", "issues": issues}
            continue

        # 3. Sin duplicados
        if df["image_id"].duplicated().any():
            issues.append("Existen image_id duplicados")

        # 4. Mismos image_id
        if set(df["image_id"]) != split_ids:
            issues.append("Los image_id no coinciden con split.csv")

        # Unir temporalmente con split para validar
        merged = pd.merge(df, split_df[["image_id", "class_id"]], on="image_id", how="left")
        
        # 5. Coincidencia label vs class_id
        if "label" in df.columns:
            if not (merged["label"] == merged["class_id"]).all():
                issues.append("La columna label en features no coincide con class_id del split")

        # 6. NaN o Inf
        features_only = df.drop(columns=[c for c in meta_cols if c in df.columns])
        if features_only.isna().any().any():
            issues.append("Existen valores NaN en las características")
        if np.isinf(features_only.values).any():
            issues.append("Existen valores Inf en las características")
            
        # 7. Exclusivamente numéricas
        if not all(pd.api.types.is_numeric_dtype(features_only[c]) for c in features_only.columns):
            issues.append("Existen características no numéricas")

        # 8. Número de características
        if len(features_only.columns) != expected_counts[desc]:
            issues.append(f"Cantidad de características incorrecta: {len(features_only.columns)} (esperado {expected_counts[desc]})")

        # 9. Características constantes
        const_cols = [col for col in features_only.columns if features_only[col].nunique() <= 1]
        if const_cols:
            issues.append(f"Existen {len(const_cols)} características completamente constantes")

        status = "PASSED" if not issues else "FAILED"
        validation_results[desc] = {
            "status": status,
            "issues": issues,
            "rows": len(df),
            "features": len(features_only.columns)
        }
        
        summary_data.append({
            "dataset": desc,
            "status": status,
            "rows": len(df),
            "features": len(features_only.columns),
            "issues_count": len(issues)
        })
        
        if status == "FAILED":
            print(f"[ERROR] {desc.upper()} falló la validación: {issues}", flush=True)

    # 10. Validar 4 clases en el split (0, 1, 2, 3)
    unique_classes = sorted(split_df["class_id"].unique())
    if unique_classes != [0, 1, 2, 3]:
        print(f"[ERROR] Las clases en split.csv no son exactamente [0, 1, 2, 3]: {unique_classes}", flush=True)
        validation_results["split"] = {"status": "FAILED", "issues": ["Clases incorrectas en split"]}
    else:
        validation_results["split"] = {"status": "PASSED", "issues": []}

    # Guardar resultados
    with open(output_dir / "feature_dataset_validation.json", "w") as f:
        json.dump(validation_results, f, indent=4)
        
    pd.DataFrame(summary_data).to_csv(output_dir / "feature_dataset_summary.csv", index=False)

    if any(res["status"] == "FAILED" for res in validation_results.values()):
        print("[CRITICAL] Una o más validaciones fallaron. Deteniendo el proceso.", flush=True)
        sys.exit(1)
        
    print("[OK] Todas las validaciones pasaron exitosamente.", flush=True)

if __name__ == "__main__":
    main()
