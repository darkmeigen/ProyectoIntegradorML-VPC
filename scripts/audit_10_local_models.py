import os
import sys
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath("src/machine/classical"))
from data_loader import load_data, get_X_y

def run_audit():
    models = [
        ("hu", "random_forest"), ("hu", "svm"), ("hu", "decision_tree"), ("hu", "mlp"),
        ("lbp", "random_forest"), ("lbp", "svm"), ("lbp", "decision_tree"), ("lbp", "mlp"),
        ("hog", "svm"), ("hog", "decision_tree")
    ]
    
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    results_dir = base_dir / "results" / "classical" / "validation"
    comp_dir = base_dir / "results" / "classical" / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)
    
    rows = []
    
    classes = ["Afro", "Euro", "Ind", "Mest"]
    class_summaries = {}
    
    # 1. Validación de artefactos
    print("============================================================")
    print("1. VALIDACION DE ARTEFACTOS E INFERENCIA")
    print("============================================================")
    for desc, clf in models:
        model_path = base_dir / "models" / "classical" / desc / clf / "best_pipeline.joblib"
        res_folder = results_dir / f"{desc}_{clf}"
        
        metadata_path = res_folder / "metadata.json"
        cv_path = res_folder / "cv_results.csv"
        metrics_path = res_folder / "validation_metrics.json"
        class_metrics_path = res_folder / "validation_class_metrics.csv"
        pred_path = res_folder / "validation_predictions.csv"
        cm_csv = res_folder / "confusion_matrix.csv"
        cm_png = res_folder / "confusion_matrix.png"
        
        all_exist = all(p.exists() for p in [model_path, metadata_path, cv_path, metrics_path, class_metrics_path, pred_path, cm_csv, cm_png])
        print(f"[{'OK' if all_exist else 'FAIL'}] Archivos para {desc} + {clf}")
        
        if all_exist:
            # Cargar .joblib
            pipe = joblib.load(model_path)
            # Cargar datos
            _, val_df, _ = load_data(desc)
            X_val, y_val = get_X_y(val_df)
            y_pred = pipe.predict(X_val)
            if set(y_pred).issubset({0,1,2,3}):
                print(f"  -> Inferencia exitosa (Predicciones entre 0 y 3).")
            else:
                print(f"  -> [ERROR] Inferencia fuera de rango.")
            
            # Cargar metricas
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            
            # Info clase
            c_df = pd.read_csv(class_metrics_path)
            class_summaries[f"{desc}_{clf}"] = c_df
            
            # Num features
            n_features = X_val.shape[1]
            
            model_size = os.path.getsize(model_path) / (1024 * 1024)
            
            inf_time = metrics.get("inference_time_ms_per_sample", 0.0)
            
            min_recall = c_df["recall_sensitivity"].min()
            max_recall = c_df["recall_sensitivity"].max()
            
            rows.append({
                "descriptor": desc,
                "classifier": clf,
                "features": n_features,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "f1_weighted": metrics["f1_weighted"],
                "cv_f1_macro_mean": metadata["best_cv_score"],
                "cv_f1_macro_std": 0, # lo sacaremos de cv
                "min_class_recall": min_recall,
                "max_class_recall": max_recall,
                "recall_difference": max_recall - min_recall,
                "search_time_seconds": metadata["search_time"],
                "inference_time_ms": inf_time,
                "model_size_mb": model_size,
                "best_params": json.dumps(metadata["best_params"]),
                "status": "COMPLETED"
            })
            
    # Añadir los pendientes
    rows.append({"descriptor": "hog", "classifier": "random_forest", "features": 8100, "status": "PENDING", "accuracy": 0, "balanced_accuracy": 0, "f1_macro": 0, "min_class_recall": 0, "recall_difference": 0, "cv_f1_macro_mean": 0})
    rows.append({"descriptor": "hog", "classifier": "mlp", "features": 8100, "status": "PENDING", "accuracy": 0, "balanced_accuracy": 0, "f1_macro": 0, "min_class_recall": 0, "recall_difference": 0, "cv_f1_macro_mean": 0})
            
    df = pd.DataFrame(rows)
    df = df.sort_values(by=["f1_macro", "balanced_accuracy", "min_class_recall"], ascending=[False, False, False])
    
    df.to_csv(comp_dir / "current_10_models_validation.csv", index=False)
    
    # 2. Resumen en consola
    print("\n============================================================")
    print("RESUMEN DE LOS 10 MODELOS LOCALES")
    print("============================================================")
    print(f"{'Descriptor':<12} | {'Clasificador':<15} | {'Accuracy':<8} | {'Balanced Acc':<12} | {'F1 Macro':<8} | {'CV F1':<8}")
    for _, r in df.iterrows():
        if r["status"] == "COMPLETED":
            print(f"{r['descriptor']:<12} | {r['classifier']:<15} | {r['accuracy']:.4f}   | {r['balanced_accuracy']:.4f}       | {r['f1_macro']:.4f}   | {r['cv_f1_macro_mean']:.4f}")
        else:
            print(f"{r['descriptor']:<12} | {r['classifier']:<15} | PENDING  | PENDING      | PENDING  | PENDING")
            
    completed_df = df[df["status"] == "COMPLETED"]
    
    best_f1 = completed_df.iloc[0]
    best_bal = completed_df.sort_values(by="balanced_accuracy", ascending=False).iloc[0]
    fastest = completed_df.sort_values(by="search_time_seconds", ascending=True).iloc[0]
    slowest = completed_df.sort_values(by="search_time_seconds", ascending=False).iloc[0]
    max_min_rec = completed_df.sort_values(by="min_class_recall", ascending=False).iloc[0]
    max_rec_diff = completed_df.sort_values(by="recall_difference", ascending=False).iloc[0]
    
    print("\n[PROVISIONAL] Mejor modelo por F1 Macro:", f"{best_f1['descriptor']} + {best_f1['classifier']}")
    print("[PROVISIONAL] Mejor modelo por Balanced Acc:", f"{best_bal['descriptor']} + {best_bal['classifier']}")
    print("[PROVISIONAL] Modelo con mayor recall mínimo:", f"{max_min_rec['descriptor']} + {max_min_rec['classifier']}")
    print("[PROVISIONAL] Modelo con mayor diff recalls:", f"{max_rec_diff['descriptor']} + {max_rec_diff['classifier']}")
    print("[PROVISIONAL] Más rápido (búsqueda):", f"{fastest['descriptor']} + {fastest['classifier']}")
    print("[PROVISIONAL] Más lento (búsqueda):", f"{slowest['descriptor']} + {slowest['classifier']}")
    print("Modelos Pendientes: HOG + Random Forest, HOG + MLP (Requieren Colab)")
    
    # 3. Metricas por clase
    print("\n============================================================")
    print("MÉTRICAS POR CLASE (10 MODELOS LOCALES)")
    print("============================================================")
    for model_key, c_df in class_summaries.items():
        print(f"\nModelo: {model_key}")
        for i, r in c_df.iterrows():
            print(f"  Clase {classes[i]}: Prec {r['precision']:.4f}, Rec {r['recall_sensitivity']:.4f}, Spec {r['specificity']:.4f}, F1 {r['f1']:.4f}, VP {r['tp']}, FP {r['fp']}, FN {r['fn']}, VN {r['tn']}, Real {r['real_count']}")
            
    # 4. Graficas
    completed_df["model_name"] = completed_df["descriptor"] + "_" + completed_df["classifier"]
    
    def save_bar_chart(col_name, title, filename):
        plt.figure(figsize=(10,6))
        sorted_df = completed_df.sort_values(by=col_name, ascending=False)
        plt.bar(sorted_df["model_name"], sorted_df[col_name], color='skyblue')
        plt.xticks(rotation=45, ha='right')
        plt.title(title)
        plt.tight_layout()
        plt.savefig(comp_dir / filename)
        plt.close()

    save_bar_chart("f1_macro", "F1 Macro Provisional (10 Locales)", "current_10_models_f1_macro.png")
    save_bar_chart("balanced_accuracy", "Balanced Accuracy Provisional (10 Locales)", "current_10_models_balanced_accuracy.png")
    save_bar_chart("accuracy", "Accuracy Provisional (10 Locales)", "current_10_models_accuracy.png")
    save_bar_chart("search_time_seconds", "Tiempo de Búsqueda Provisional (s)", "current_10_models_training_time.png")
    
    # Class recall graph
    plt.figure(figsize=(12,6))
    bar_width = 0.2
    x = np.arange(len(completed_df["model_name"]))
    
    recalls = {c: [] for c in classes}
    for m in completed_df["model_name"]:
        c_df = class_summaries[m]
        for i, c in enumerate(classes):
            recalls[c].append(c_df.iloc[i]["recall_sensitivity"])
            
    for i, c in enumerate(classes):
        plt.bar(x + i*bar_width, recalls[c], width=bar_width, label=c)
        
    plt.xticks(x + bar_width*1.5, completed_df["model_name"], rotation=45, ha='right')
    plt.title("Recall por Clase Provisional")
    plt.legend()
    plt.tight_layout()
    plt.savefig(comp_dir / "current_10_models_class_recall.png")
    plt.close()

if __name__ == "__main__":
    run_audit()
