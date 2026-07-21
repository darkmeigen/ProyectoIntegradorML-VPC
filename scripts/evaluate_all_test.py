import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, 
    recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.abspath("src/machine/cnn"))
from data_pipeline import create_dataset

sys.path.append(os.path.abspath("src/machine/classical_optimization"))
from data_loader import load_data, get_X_y

def calculate_detailed_metrics(y_true, y_pred, y_probs=None):
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    
    prec_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    
    # Specificity, VP, FP, FN, VN
    spec_class = []
    vp = []
    fp = []
    fn = []
    vn = []
    for i in range(4):
        vp_i = cm[i, i]
        fp_i = cm[:, i].sum() - vp_i
        fn_i = cm[i, :].sum() - vp_i
        vn_i = cm.sum() - (vp_i + fp_i + fn_i)
        
        spec_i = vn_i / (vn_i + fp_i) if (vn_i + fp_i) > 0 else 0
        
        vp.append(int(vp_i))
        fp.append(int(fp_i))
        fn.append(int(fn_i))
        vn.append(int(vn_i))
        spec_class.append(float(spec_i))
        
    rec_min = np.min(rec_class)
    rec_diff = np.max(rec_class) - rec_min
    
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "precision_class": prec_class.tolist(),
        "recall_class": rec_class.tolist(),
        "f1_class": f1_class.tolist(),
        "specificity_class": spec_class,
        "vp": vp,
        "fp": fp,
        "fn": fn,
        "vn": vn,
        "recall_min": float(rec_min),
        "recall_diff": float(rec_diff)
    }, cm

def save_plots_and_csvs(metrics, cm, y_true, y_pred, output_dir, prefix, class_names):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # JSON
    with open(output_dir / f"{prefix}_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    # Class metrics CSV
    class_df = pd.DataFrame({
        "clase": class_names,
        "precision": metrics["precision_class"],
        "recall": metrics["recall_class"],
        "f1": metrics["f1_class"],
        "specificity": metrics["specificity_class"],
        "VP": metrics["vp"],
        "FP": metrics["fp"],
        "FN": metrics["fn"],
        "VN": metrics["vn"]
    })
    class_df.to_csv(output_dir / f"{prefix}_test_class_metrics.csv", index=False)
    
    # Predictions
    pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred
    }).to_csv(output_dir / f"{prefix}_test_predictions.csv", index=False)
    
    # Confusion matrix CSV
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        output_dir / f"{prefix}_confusion_matrix.csv"
    )
    
    # CM Plot Absolute
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Matriz de Confusión - Test ({prefix})')
    plt.ylabel('Verdadero')
    plt.xlabel('Predicción')
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_confusion_matrix.png")
    plt.close()
    
    # CM Plot Normalized
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
    plt.title(f'Matriz de Confusión Normalizada - Test ({prefix})')
    plt.ylabel('Verdadero')
    plt.xlabel('Predicción')
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_confusion_matrix_normalized.png")
    plt.close()

def main():
    base_dir = Path.cwd()
    class_names = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
    
    models_dir = base_dir / "models"
    data_dir = base_dir / "data" / "metadata"
    split_csv = data_dir / "split.csv"
    
    out_classical = base_dir / "results" / "classical" / "final_test"
    out_cnn = base_dir / "results" / "cnn" / "experiments" / "balanced_batches" / "test"
    
    # 1. EVAL CNN
    cnn_path = models_dir / "cnn" / "experiments" / "balanced_batches" / "best_model_finetuned.keras"
    if cnn_path.exists():
        print("Evaluando CNN Balanced Batches...")
        model_cnn = tf.keras.models.load_model(cnn_path)
        test_ds, n_test = create_dataset(str(split_csv), 'test', batch_size=16, augment=False)
        
        y_true_cnn = []
        y_pred_cnn = []
        
        t0 = time.time()
        for x, y in test_ds:
            y_true_cnn.extend(y.numpy())
            preds = model_cnn.predict(x, verbose=0)
            y_pred_cnn.extend(np.argmax(preds, axis=1))
        t_inf = time.time() - t0
        
        metrics, cm = calculate_detailed_metrics(y_true_cnn, y_pred_cnn)
        metrics["inference_time_total"] = float(t_inf)
        metrics["inference_time_per_image"] = float(t_inf / max(1, n_test))
        metrics["model_size_mb"] = os.path.getsize(cnn_path) / (1024*1024)
        
        preds_dist = pd.Series(y_pred_cnn).value_counts().to_dict()
        metrics["predictions_distribution"] = {int(k): int(v) for k,v in preds_dist.items()}
        
        save_plots_and_csvs(metrics, cm, y_true_cnn, y_pred_cnn, out_cnn, "cnn_balanced_batches", class_names)
        
    # 2. EVAL CLASSICAL SVM
    svm_path = models_dir / "classical" / "optimized" / "finalists" / "svm_finalist.joblib"
    if svm_path.exists():
        print("Evaluando LBP + SVM...")
        svm_model = joblib.load(svm_path)
        _, _, test_df = load_data("lbp")
        X_test, y_test = get_X_y(test_df)
        
        t0 = time.time()
        y_pred = svm_model.predict(X_test)
        t_inf = time.time() - t0
        n_test = len(y_test)
        
        metrics, cm = calculate_detailed_metrics(y_test, y_pred)
        metrics["inference_time_total"] = float(t_inf)
        metrics["inference_time_per_image"] = float(t_inf / max(1, n_test))
        metrics["model_size_mb"] = os.path.getsize(svm_path) / (1024*1024)
        
        preds_dist = pd.Series(y_pred).value_counts().to_dict()
        metrics["predictions_distribution"] = {int(k): int(v) for k,v in preds_dist.items()}
        
        save_plots_and_csvs(metrics, cm, y_test, y_pred, out_classical, "svm_lbp", class_names)
        
    # 3. EVAL CLASSICAL RF
    rf_path = models_dir / "classical" / "optimized" / "finalists" / "random_forest_finalist.joblib"
    if rf_path.exists():
        print("Evaluando HOG + RF...")
        rf_model = joblib.load(rf_path)
        _, _, test_df = load_data("hog")
        X_test, y_test = get_X_y(test_df)
        
        t0 = time.time()
        y_pred = rf_model.predict(X_test)
        t_inf = time.time() - t0
        n_test = len(y_test)
        
        metrics, cm = calculate_detailed_metrics(y_test, y_pred)
        metrics["inference_time_total"] = float(t_inf)
        metrics["inference_time_per_image"] = float(t_inf / max(1, n_test))
        metrics["model_size_mb"] = os.path.getsize(rf_path) / (1024*1024)
        
        preds_dist = pd.Series(y_pred).value_counts().to_dict()
        metrics["predictions_distribution"] = {int(k): int(v) for k,v in preds_dist.items()}
        
        save_plots_and_csvs(metrics, cm, y_test, y_pred, out_classical, "random_forest_hog", class_names)
        
    print("Test finalizado exitosamente.", flush=True)

if __name__ == "__main__":
    main()
