import os
import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")

def main():
    print("==================================================")
    print("[INFO] INICIANDO EVALUACIÓN Y RESUMEN DE SAM")
    print("==================================================")

    sam_dir = base_dir / 'models' / 'cnn' / 'experiments' / 'sam'
    results_dir = base_dir / 'results' / 'cnn' / 'experiments' / 'sam'
    
    (results_dir / 'confusion_matrices').mkdir(parents=True, exist_ok=True)
    (results_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    (results_dir / 'graphics').mkdir(parents=True, exist_ok=True)

    split_csv = base_dir / 'data' / 'metadata' / 'split.csv'
    df = pd.read_csv(split_csv)
    val_df = df[df['split'] == 'validation']
    
    paths = [str(base_dir / 'data' / 'raw' / p) for p in val_df['relative_path'].values]
    labels = val_df['class_id'].values
    
    def parse_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, [224, 224])
        img = tf.keras.applications.vgg16.preprocess_input(img)
        return img, label
        
    val_ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    val_ds = val_ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.batch(16)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    
    y_true = []
    for _, y in val_ds:
        y_true.extend(y.numpy())
    y_true = np.array(y_true)

    seeds = [42, 52, 62]
    all_metrics = []

    for seed in seeds:
        meta_path = sam_dir / f'seed_{seed}' / 'metadata.json'
        if not meta_path.exists():
            print(f"[WARNING] No metadata found for seed {seed}")
            continue
        with open(meta_path, 'r') as f:
            meta = json.load(f)
            
        winner = meta['winner_stage']
        model_path = sam_dir / f'seed_{seed}' / f'best_stage{winner}.keras'
        print(f"[INFO] Evaluando Seed {seed} con Etapa {winner}")
        
        model = tf.keras.models.load_model(str(model_path))
        
        y_pred = []
        for x, _ in val_ds:
            preds = model.predict(x, verbose=0)
            y_pred.extend(np.argmax(preds, axis=1))
        y_pred = np.array(y_pred)
        
        # Guardar predicciones crudas
        pred_df = pd.DataFrame({'true_class': y_true, 'predicted_class': y_pred})
        pred_df.to_csv(results_dir / 'predictions' / f'seed_{seed}_predictions.csv', index=False)
        
        # Matriz de confusión
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'SAM Confusion Matrix (Seed {seed})')
        plt.ylabel('True Class')
        plt.xlabel('Predicted Class')
        plt.savefig(results_dir / 'confusion_matrices' / f'seed_{seed}_cm.png')
        plt.close()
        
        # Matriz normalizada
        cmn = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        plt.figure(figsize=(6,5))
        sns.heatmap(cmn, annot=True, fmt='.2f', cmap='Blues')
        plt.title(f'SAM Normalized CM (Seed {seed})')
        plt.ylabel('True Class')
        plt.xlabel('Predicted Class')
        plt.savefig(results_dir / 'confusion_matrices' / f'seed_{seed}_cmn.png')
        plt.close()
        
        f1_mac = f1_score(y_true, y_pred, average='macro', zero_division=0)
        bacc = balanced_accuracy_score(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        prec_mac = precision_score(y_true, y_pred, average='macro', zero_division=0)
        rec_mac = recall_score(y_true, y_pred, average='macro', zero_division=0)
        recalls = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1s = f1_score(y_true, y_pred, average=None, zero_division=0)
        min_rec = np.min(recalls)
        diff_rec = np.max(recalls) - min_rec
        
        all_metrics.append({
            'seed': seed,
            'f1_macro': f1_mac,
            'balanced_accuracy': bacc,
            'accuracy': acc,
            'precision_macro': prec_mac,
            'recall_macro': rec_mac,
            'recall_min': min_rec,
            'recall_diff': diff_rec,
            'time_total_s': meta['time_stage1_s'] + meta['time_stage2_s'],
            'winner_stage': winner
        })
        
    df_metrics = pd.DataFrame(all_metrics)
    df_metrics.to_csv(results_dir / 'metrics_by_seed.csv', index=False)
    
    # Agregar summary
    summary = {
        'f1_macro': {'mean': df_metrics['f1_macro'].mean(), 'std': df_metrics['f1_macro'].std(), 'max': df_metrics['f1_macro'].max(), 'min': df_metrics['f1_macro'].min()},
        'balanced_accuracy': {'mean': df_metrics['balanced_accuracy'].mean(), 'std': df_metrics['balanced_accuracy'].std()},
        'accuracy': {'mean': df_metrics['accuracy'].mean(), 'std': df_metrics['accuracy'].std()},
        'recall_min': {'mean': df_metrics['recall_min'].mean(), 'std': df_metrics['recall_min'].std()}
    }
    
    with open(results_dir / 'sam_validation_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
        
    df_agg = pd.DataFrame(summary).T
    df_agg.to_csv(results_dir / 'aggregated_metrics.csv')

    # Seleccionar ganador
    best_seed = df_metrics.sort_values(
        by=['f1_macro', 'balanced_accuracy', 'recall_min', 'recall_diff'], 
        ascending=[False, False, False, True]
    ).iloc[0]
    
    best_seed_val = int(best_seed['seed'])
    print(f"[INFO] Mejor Seed de SAM: {best_seed_val} con F1={best_seed['f1_macro']:.4f}")
    
    # Copiar el selected
    import shutil
    selected_dir = sam_dir / 'selected_model'
    selected_dir.mkdir(parents=True, exist_ok=True)
    winner_stage_of_best = int(best_seed['winner_stage'])
    shutil.copy2(sam_dir / f'seed_{best_seed_val}' / f'best_stage{winner_stage_of_best}.keras', selected_dir / 'sam_selected.keras')
    
    meta_selected = {
        "selected_seed": best_seed_val,
        "selected_stage": winner_stage_of_best,
        "metrics": best_seed.to_dict()
    }
    with open(selected_dir / 'metadata.json', 'w') as f:
        json.dump(meta_selected, f, indent=4)

    # ----------------------------------------------------
    # COMPARATIVA VS VGG16 BALANCED BATCHES
    # ----------------------------------------------------
    old_results_dir = base_dir / 'results' / 'cnn' / 'experiments' / 'balanced_batches'
    with open(old_results_dir / 'validation_metrics.json', 'r') as f:
        old_metrics = json.load(f)
        
    f1_old = old_metrics['f1_macro']
    bacc_old = old_metrics['balanced_accuracy']
    acc_old = old_metrics['accuracy']
    old_recalls = [old_metrics['class_metrics'][str(c)]['recall'] for c in range(4)]
    old_min_rec = min(old_recalls)

    # Gráfico comparativo
    models = ['VGG16 Balanced\n(Anterior)', f'SAM\n(Promedio)', f'SAM\n(Mejor Seed {best_seed_val})']
    f1s = [f1_old, summary['f1_macro']['mean'], best_seed['f1_macro']]
    baccs = [bacc_old, summary['balanced_accuracy']['mean'], best_seed['balanced_accuracy']]
    accs = [acc_old, summary['accuracy']['mean'], best_seed['accuracy']]
    minrecs = [old_min_rec, summary['recall_min']['mean'], best_seed['recall_min']]
    
    def plot_metric(values, title, fname):
        plt.figure(figsize=(7,5))
        sns.barplot(x=models, y=values, palette='viridis')
        for i, v in enumerate(values):
            plt.text(i, v + 0.01, f"{v:.4f}", ha='center', va='bottom')
        plt.title(title)
        plt.ylim(0, 1.1)
        plt.savefig(results_dir / 'graphics' / fname)
        plt.close()

    plot_metric(f1s, 'Comparación F1 Macro (Validation)', 'sam_vs_vgg16_f1_macro.png')
    plot_metric(baccs, 'Comparación Balanced Accuracy (Validation)', 'sam_vs_vgg16_balanced_accuracy.png')
    plot_metric(accs, 'Comparación Accuracy (Validation)', 'sam_vs_vgg16_accuracy.png')
    plot_metric(minrecs, 'Comparación Recall Mínimo (Validation)', 'sam_vs_vgg16_recall_min.png')
    
    # Sam Audit
    audit = {
        "test_was_consulted": False,
        "split_modified": False,
        "old_models_overwritten": False,
        "seeds_executed": seeds,
        "winner_seed": best_seed_val,
        "architecture_hidden_layers": 16,
        "comparison_old_f1": f1_old,
        "comparison_new_f1": best_seed['f1_macro'],
        "sam_improved": bool(best_seed['f1_macro'] > f1_old)
    }
    with open(results_dir / 'sam_audit.json', 'w') as f:
        json.dump(audit, f, indent=4)
        
    print("[INFO] Evaluación y auditoría completada.")

if __name__ == "__main__":
    main()
