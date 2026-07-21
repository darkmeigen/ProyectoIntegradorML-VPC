import json
import pandas as pd
from pathlib import Path
import numpy as np

def main():
    base_dir = Path(".")
    results_dir = base_dir / "results" / "experiments" / "balancing"
    
    with open(results_dir / "evaluation_results.json", "r") as f:
        results = json.load(f)
        
    rows = []
    
    for key, data in results.items():
        if "A_hist" in key:
            escenario = "Referencia Histórica"
            seed = "N/A"
            modelo = "SVM (LBP)" if "svm" in key else "RF (HOG)"
        elif "B_control" in key:
            escenario = "Control Original"
            seed = "N/A"
            modelo = "SVM (LBP)" if "svm" in key else "RF (HOG)"
        elif "C_undersampling" in key:
            escenario = "Undersampling"
            seed = key.split("_seed_")[1][:2]
            modelo = "SVM (LBP)" if "svm" in key else "RF (HOG)"
        elif "D_oversampling" in key:
            escenario = "Oversampling"
            seed = key.split("_seed_")[1][:2]
            modelo = "SVM (LBP)" if "svm" in key else "RF (HOG)"
        else:
            continue
            
        val = data["val"]
        train_orig = data["train_orig"]
        
        row = {
            "Escenario": escenario,
            "Modelo": modelo,
            "Seed": seed,
            "Val_Accuracy": round(val["accuracy"], 4),
            "Val_Balanced_Accuracy": round(val["balanced_accuracy"], 4),
            "Val_F1_Macro": round(val["f1_macro"], 4),
            "Val_F1_Weighted": round(val["f1_weighted"], 4),
            "Val_Recall_Min": round(val["recall_min"], 4),
            "Val_Recall_Max": round(val["recall_max"], 4),
            "Val_Recall_Diff": round(val["recall_diff"], 4),
            "Train_Orig_F1_Macro": round(train_orig["f1_macro"], 4),
            "Overfitting_Gap_F1": round(data["gap_val_train_orig"], 4),
            "Inference_Time_Val_ms": round(val["inference_time"] * 1000, 2),
            "Train_Time_s": round(data["train_set"]["train_time"], 2),
            "Model_Size_KB": round(val["model_size"] / 1024, 2)
        }
        rows.append(row)
        
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "balancing_report.csv", index=False)
    
    # Generate aggregated summary for Undersampling and Oversampling
    agg_rows = []
    
    for escenario in ["Undersampling", "Oversampling"]:
        for modelo in ["SVM (LBP)", "RF (HOG)"]:
            sub = df[(df["Escenario"] == escenario) & (df["Modelo"] == modelo)]
            if len(sub) == 0: continue
            agg_rows.append({
                "Escenario": escenario + " (Mean ± Std)",
                "Modelo": modelo,
                "Val_Accuracy": f"{sub['Val_Accuracy'].mean():.4f} ± {sub['Val_Accuracy'].std():.4f}",
                "Val_Balanced_Accuracy": f"{sub['Val_Balanced_Accuracy'].mean():.4f} ± {sub['Val_Balanced_Accuracy'].std():.4f}",
                "Val_F1_Macro": f"{sub['Val_F1_Macro'].mean():.4f} ± {sub['Val_F1_Macro'].std():.4f}",
                "Val_Recall_Min": f"{sub['Val_Recall_Min'].mean():.4f} ± {sub['Val_Recall_Min'].std():.4f}",
                "Overfitting_Gap_F1": f"{sub['Overfitting_Gap_F1'].mean():.4f} ± {sub['Overfitting_Gap_F1'].std():.4f}",
            })
            
    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(results_dir / "balancing_report_aggregated.csv", index=False)
    print("Reportes generados en results/experiments/balancing/")

if __name__ == "__main__":
    main()
