import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_metrics(filepath):
    if not filepath.exists():
        return None
    with open(filepath, 'r') as f:
        return json.load(f)

def get_recall_stats(class_metrics):
    recalls = []
    for c in sorted(list(class_metrics.keys())):
        recalls.append(class_metrics[c]['recall'])
    
    min_rec = min(recalls)
    max_rec = max(recalls)
    diff_rec = max_rec - min_rec
    return min_rec, diff_rec

def main():
    base_dir = Path(__file__).resolve().parents[3]
    results_dir = base_dir / 'results' / 'cnn'
    
    exp_dir = results_dir / 'experiments'
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    baseline_metrics_path = results_dir / 'baseline' / 'validation_metrics.json'
    balanced_metrics_path = exp_dir / 'balanced_batches' / 'validation_metrics.json'
    focal_metrics_path = exp_dir / 'focal_loss' / 'validation_metrics.json'
    
    metrics = {
        "Baseline": load_metrics(baseline_metrics_path),
        "Balanced Batches": load_metrics(balanced_metrics_path),
        "Focal Loss": load_metrics(focal_metrics_path)
    }
    
    records = []
    
    for name, data in metrics.items():
        if data is None:
            print(f"[WARNING] No se encontraron métricas para {name}")
            continue
            
        f1_macro = data.get('f1_macro', 0)
        bacc = data.get('balanced_accuracy', 0)
        prec_macro = data.get('precision_macro', 0)
        
        # En el baseline lo llamamos TP_per_class etc y 'specificity_per_class', no class_metrics
        if 'class_metrics' in data:
            min_rec, diff_rec = get_recall_stats(data['class_metrics'])
        else:
            # Baseline compatibility
            tp_dict = data.get('TP_per_class', {})
            fn_dict = data.get('FN_per_class', {})
            recalls = []
            for c in ['0', '1', '2', '3']:
                tp = tp_dict.get(c, 0)
                fn = fn_dict.get(c, 0)
                rec = tp / (tp + fn) if (tp+fn) > 0 else 0
                recalls.append(rec)
            min_rec = min(recalls)
            max_rec = max(recalls)
            diff_rec = max_rec - min_rec
            
        records.append({
            "Experiment": name,
            "F1 Macro": f1_macro,
            "Balanced Accuracy": bacc,
            "Min Recall": min_rec,
            "Recall Diff (Max-Min)": diff_rec,
            "Precision Macro": prec_macro
        })
        
    df = pd.DataFrame(records)
    df.to_csv(exp_dir / 'cnn_balance_comparison.csv', index=False)
    print("\n[INFO] Comparación guardada en cnn_balance_comparison.csv")
    print(df.to_string(index=False))
    
    # Selection Logic
    df_sorted = df.sort_values(
        by=['F1 Macro', 'Balanced Accuracy', 'Min Recall', 'Recall Diff (Max-Min)', 'Precision Macro'],
        ascending=[False, False, False, True, False]
    )
    
    best_model = df_sorted.iloc[0]['Experiment']
    print(f"\n[WINNER] El mejor modelo según los criterios de validación es: {best_model}")
    
    # Plotting
    # We will plot F1 Macro, Balanced Accuracy, and Min Recall
    df_melted = df.melt(id_vars='Experiment', value_vars=['F1 Macro', 'Balanced Accuracy', 'Min Recall'], 
                        var_name='Metric', value_name='Score')
                        
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_melted, x='Experiment', y='Score', hue='Metric')
    plt.ylim(0, 1.0)
    plt.title('Comparación de Estrategias de Balanceo (Validation)')
    plt.ylabel('Score')
    plt.savefig(exp_dir / 'cnn_balance_comparison.png')
    plt.close()

if __name__ == "__main__":
    main()
