import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def set_style():
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12})

def plot_baseline_vs_optimized(base_dir, res_dir):
    df_path = res_dir / "comparisons" / "baseline_vs_optimized.csv"
    if not df_path.exists(): return
    
    df = pd.read_csv(df_path)
    
    # 1. F1 Macro Comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="descriptor", y="validation_f1_macro", hue="phase")
    plt.title("F1 Macro: Baseline vs Optimizado (SVM & RF)")
    plt.ylim(0, 1.0)
    plt.savefig(res_dir / "graphics" / "baseline_vs_optimized_f1.png", bbox_inches='tight', dpi=300)
    plt.close()

def plot_6_optimized(base_dir, res_dir):
    df_path = res_dir / "comparisons" / "six_optimized_models.csv"
    if not df_path.exists(): return
    
    df = pd.read_csv(df_path)
    df["model_name"] = df["descriptor"].str.upper() + " + " + df["classifier"].str.upper()
    
    metrics = {
        "validation_f1_macro": "F1 Macro",
        "validation_balanced_accuracy": "Balanced Accuracy",
        "validation_accuracy": "Accuracy",
        "minimum_class_recall": "Recall Minimo",
        "training_time_seconds": "Tiempo de Búsqueda (s)",
        "model_size_mb": "Tamaño del Modelo (MB)"
    }
    
    for col, title in metrics.items():
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x="model_name", y=col, color="steelblue")
        plt.title(f"{title} por Combinación")
        plt.xticks(rotation=45, ha="right")
        if "time" not in col and "size" not in col:
            plt.ylim(0, 1.0)
        plt.tight_layout()
        plt.savefig(res_dir / "graphics" / f"opt_{col}.png", dpi=300)
        plt.close()

def plot_stability(base_dir, res_dir):
    # Boxplot of CV RepeatedStratifiedKFold scores
    records = []
    for clf in ["svm", "random_forest"]:
        for desc in ["hu", "hog", "lbp"]:
            stab_file = res_dir / "stability" / f"{desc}_{clf}_stability.csv"
            if stab_file.exists():
                stab_df = pd.read_csv(stab_file)
                for score in stab_df["test_f1_macro"]:
                    records.append({
                        "model": f"{desc.upper()}+{clf.upper()}",
                        "f1_macro": score
                    })
    if records:
        df_stab = pd.DataFrame(records)
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=df_stab, x="model", y="f1_macro", color="lightblue")
        plt.title("Estabilidad (RepeatedStratifiedKFold) - F1 Macro")
        plt.xticks(rotation=45, ha="right")
        plt.ylim(0, 1.0)
        plt.tight_layout()
        plt.savefig(res_dir / "graphics" / "stability_boxplot.png", dpi=300)
        plt.close()

def main():
    print("--- GENERANDO GRAFICAS ---", flush=True)
    base_dir = Path.cwd()
    res_dir = base_dir / "results" / "classical" / "optimized"
    (res_dir / "graphics").mkdir(parents=True, exist_ok=True)
    
    set_style()
    plot_baseline_vs_optimized(base_dir, res_dir)
    plot_6_optimized(base_dir, res_dir)
    plot_stability(base_dir, res_dir)
    print(f"Graficas generadas en {res_dir / 'graphics'}", flush=True)

if __name__ == "__main__":
    main()
