import json

def main():
    # 64 Validation samples
    y_true = ["Mestizos"] * 42 + ["Afro-ecuadorians"] * 8 + ["Indigenous"] * 7 + ["European descendants"] * 7
    y_pred = ["Mestizos"] * 64
    
    classes = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
    
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, precision_score, recall_score, confusion_matrix
    
    acc = accuracy_score(y_true, y_pred)
    f1_mac = f1_score(y_true, y_pred, average="macro", labels=classes)
    f1_wei = f1_score(y_true, y_pred, average="weighted", labels=classes)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec_mac = precision_score(y_true, y_pred, average="macro", labels=classes, zero_division=0)
    rec_mac = recall_score(y_true, y_pred, average="macro", labels=classes, zero_division=0)
    
    rec_cls = recall_score(y_true, y_pred, average=None, labels=classes, zero_division=0)
    min_rec = float(min(rec_cls))
    
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    summary = {
        "variant": "majority_class_baseline",
        "predicted_class": "Mestizos",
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
            "recall": {classes[i]: float(rec_cls[i]) for i in range(len(classes))}
        },
        "confusion_matrix": cm.tolist()
    }
    
    out_path = "results/cnn/experiments/mobilenetv2_friend/majority_class_baseline.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)

if __name__ == "__main__":
    main()
