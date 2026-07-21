import json
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, precision_score, recall_score, confusion_matrix
from tensorflow.keras.models import load_model

from src.machine.cnn.mobilenetv2_friend.faithful.config import MODELS_FAITHFUL_DIR, RESULTS_FAITHFUL_DIR, SEED, CLASS_NAMES
from src.machine.cnn.mobilenetv2_friend.faithful.data_loader import get_data_loaders

def evaluate_model(model_path, val_gen, out_prefix, results_dir):
    print(f"Evaluando {model_path}...")
    model = load_model(str(model_path))
    
    val_gen.reset()
    y_pred_prob = model.predict(val_gen)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = val_gen.classes
    
    # Save predictions
    df_preds = pd.DataFrame({
        "image_id": val_gen.filenames,
        "true_class": [CLASS_NAMES[i] for i in y_true],
        "pred_class": [CLASS_NAMES[i] for i in y_pred],
        "prob_Afro-ecuadorians": y_pred_prob[:, 0],
        "prob_European_descendants": y_pred_prob[:, 1],
        "prob_Indigenous": y_pred_prob[:, 2],
        "prob_Mestizos": y_pred_prob[:, 3]
    })
    df_preds.to_csv(results_dir / f"predictions_{out_prefix}.csv", index=False)
    
    # Metrics
    acc = accuracy_score(y_true, y_pred)
    f1_mac = f1_score(y_true, y_pred, average="macro", labels=range(len(CLASS_NAMES)))
    f1_wei = f1_score(y_true, y_pred, average="weighted", labels=range(len(CLASS_NAMES)))
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec_mac = precision_score(y_true, y_pred, average="macro", labels=range(len(CLASS_NAMES)), zero_division=0)
    rec_mac = recall_score(y_true, y_pred, average="macro", labels=range(len(CLASS_NAMES)), zero_division=0)
    
    rec_cls = recall_score(y_true, y_pred, average=None, labels=range(len(CLASS_NAMES)), zero_division=0)
    f1_cls = f1_score(y_true, y_pred, average=None, labels=range(len(CLASS_NAMES)), zero_division=0)
    min_rec = float(np.min(rec_cls))
    
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))
    
    true_counts = pd.Series(y_true).value_counts().to_dict()
    pred_counts = pd.Series(y_pred).value_counts().to_dict()
    
    dist_true = {CLASS_NAMES[k]: v for k, v in true_counts.items()}
    dist_pred = {CLASS_NAMES[k]: v for k, v in pred_counts.items()}
    
    for c in CLASS_NAMES:
        if c not in dist_pred: dist_pred[c] = 0
        if c not in dist_true: dist_true[c] = 0
        
    summary = {
        "variant": f"faithful_{out_prefix}",
        "seed": SEED,
        "metrics": {
            "accuracy": float(acc),
            "f1_macro": float(f1_mac),
            "f1_weighted": float(f1_wei),
            "balanced_accuracy": float(bal_acc),
            "precision_macro": float(prec_mac),
            "recall_macro": float(rec_mac),
            "recall_min": float(min_rec)
        },
        "class_metrics": {
            "recall": {CLASS_NAMES[i]: float(rec_cls[i]) for i in range(len(CLASS_NAMES))},
            "f1": {CLASS_NAMES[i]: float(f1_cls[i]) for i in range(len(CLASS_NAMES))}
        },
        "distributions": {
            "true_labels": dist_true,
            "predictions": dist_pred
        },
        "confusion_matrix": cm.tolist()
    }
    
    out_path = results_dir / f"verified_summary_{out_prefix}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
        
    return summary

def main():
    run_models_dir = MODELS_FAITHFUL_DIR / f"faithful_seed_{SEED}"
    run_results_dir = RESULTS_FAITHFUL_DIR / f"faithful_seed_{SEED}"
    
    _, val_gen, _ = get_data_loaders()
    
    best_model_path = run_models_dir / "best_model.keras"
    if best_model_path.exists():
        evaluate_model(best_model_path, val_gen, "best", run_results_dir)
        
    final_model_path = run_models_dir / "final_epoch_model.keras"
    if final_model_path.exists():
        evaluate_model(final_model_path, val_gen, "final", run_results_dir)
        
    # Generate overall verified_summary.json combining both
    hist = pd.read_csv(run_results_dir / "history.csv")
    
    try:
        with open(run_results_dir / "verified_summary_best.json", "r") as f:
            best_summary = json.load(f)
    except:
        best_summary = {}
        
    try:
        with open(run_results_dir / "verified_summary_final.json", "r") as f:
            final_summary = json.load(f)
    except:
        final_summary = {}

    best_epoch = int(hist["val_f1_macro"].idxmax()) + 1
    best_metrics = hist.iloc[best_epoch - 1].to_dict()
    final_metrics = hist.iloc[-1].to_dict()
    
    trainable_params = 393604
    try:
        with open(run_results_dir / "model_architecture.txt", "r") as f:
            for line in f:
                if "Trainable params:" in line:
                    trainable_params = int(line.split(":")[1].replace(",", "").strip())
    except:
        pass
        
    overall_summary = {
        "variant": "faithful",
        "seed": SEED,
        "best_model": best_summary,
        "final_model": final_summary,
        "training": {
            "best_epoch": best_epoch,
            "metrics_best_checkpoint": best_metrics,
            "metrics_final_epoch": final_metrics,
            "trainable_parameters": trainable_params
        }
    }
    
    with open(run_results_dir / "verified_summary.json", "w") as f:
        json.dump(overall_summary, f, indent=4)
        
    print(f"Overall summary saved to {run_results_dir}/verified_summary.json")

if __name__ == "__main__":
    main()
