import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def main():
    base_dir = Path.cwd()
    res_dir = base_dir / "results"
    comp_dir = res_dir / "final_comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    
    # Paths to metrics
    cnn_test = res_dir / "cnn" / "experiments" / "balanced_batches" / "test" / "cnn_balanced_batches_test_metrics.json"
    cnn_val = res_dir / "cnn" / "experiments" / "balanced_batches" / "validation_metrics.json"
    
    svm_test = res_dir / "classical" / "final_test" / "svm_lbp_test_metrics.json"
    rf_test = res_dir / "classical" / "final_test" / "random_forest_hog_test_metrics.json"
    
    svm_val = base_dir / "models" / "classical" / "optimized" / "svm" / "lbp" / "metadata.json"
    rf_val = base_dir / "models" / "classical" / "optimized" / "random_forest" / "hog" / "metadata.json"
    
    rows = []
    
    # CNN
    if cnn_test.exists():
        with open(cnn_test, "r") as f: c_test = json.load(f)
        with open(cnn_val, "r") as f: c_val = json.load(f)
        
        rows.append({
            "Model": "CNN Balanced Batches",
            "Family": "Deep Learning",
            "Validation_F1_Macro": c_val.get("f1_macro", 0),
            "Test_F1_Macro": c_test["f1_macro"],
            "Change_F1_Macro": c_test["f1_macro"] - c_val.get("f1_macro", 0),
            "Test_Balanced_Accuracy": c_test["balanced_accuracy"],
            "Test_Accuracy": c_test["accuracy"],
            "Test_Recall_Min": c_test["recall_min"],
            "Inference_Time_s": c_test["inference_time_total"],
            "Model_Size_MB": c_test["model_size_mb"]
        })
        
    # SVM
    if svm_test.exists():
        with open(svm_test, "r") as f: s_test = json.load(f)
        with open(svm_val, "r") as f: s_val = json.load(f)
        
        rows.append({
            "Model": "LBP + SVM",
            "Family": "Classical",
            "Validation_F1_Macro": s_val.get("best_cv_score", 0),
            "Test_F1_Macro": s_test["f1_macro"],
            "Change_F1_Macro": s_test["f1_macro"] - s_val.get("best_cv_score", 0),
            "Test_Balanced_Accuracy": s_test["balanced_accuracy"],
            "Test_Accuracy": s_test["accuracy"],
            "Test_Recall_Min": s_test["recall_min"],
            "Inference_Time_s": s_test["inference_time_total"],
            "Model_Size_MB": s_test["model_size_mb"]
        })
        
    # RF
    if rf_test.exists():
        with open(rf_test, "r") as f: r_test = json.load(f)
        with open(rf_val, "r") as f: r_val = json.load(f)
        
        rows.append({
            "Model": "HOG + Random Forest",
            "Family": "Classical",
            "Validation_F1_Macro": r_val.get("best_cv_score", 0),
            "Test_F1_Macro": r_test["f1_macro"],
            "Change_F1_Macro": r_test["f1_macro"] - r_val.get("best_cv_score", 0),
            "Test_Balanced_Accuracy": r_test["balanced_accuracy"],
            "Test_Accuracy": r_test["accuracy"],
            "Test_Recall_Min": r_test["recall_min"],
            "Inference_Time_s": r_test["inference_time_total"],
            "Model_Size_MB": r_test["model_size_mb"]
        })
        
    df = pd.DataFrame(rows)
    df.to_csv(comp_dir / "cnn_vs_classical_test.csv", index=False)
    
    # Graphics
    sns.set_theme(style="whitegrid")
    metrics_to_plot = [
        ("Test_F1_Macro", "f1_macro_comparison.png", "F1 Macro (Test)"),
        ("Test_Balanced_Accuracy", "balanced_accuracy_comparison.png", "Balanced Accuracy (Test)"),
        ("Test_Accuracy", "accuracy_comparison.png", "Accuracy (Test)"),
        ("Test_Recall_Min", "minimum_recall_comparison.png", "Recall Mínimo por Clase (Test)")
    ]
    
    for col, filename, title in metrics_to_plot:
        plt.figure(figsize=(8, 6))
        sns.barplot(x="Model", y=col, hue="Family", data=df, dodge=False)
        plt.title(title)
        plt.ylim(0, 1)
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig(comp_dir / filename)
        plt.close()
        
    # Cost Comparison
    cost_df = df[["Model", "Family", "Inference_Time_s", "Model_Size_MB"]]
    cost_df.to_csv(comp_dir / "computational_cost_comparison.csv", index=False)
    
    plt.figure(figsize=(8, 6))
    sns.barplot(x="Model", y="Inference_Time_s", hue="Family", data=df, dodge=False)
    plt.title("Tiempo de Inferencia (Test Total)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(comp_dir / "inference_time_comparison.png")
    plt.close()
    
    print("Comparación final generada exitosamente.", flush=True)

if __name__ == "__main__":
    main()
