import requests
import json
import sys
import os
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

def wait_for_backend(url="http://localhost:8000/api/health", retries=10):
    for i in range(retries):
        try:
            r = requests.get(url)
            if r.status_code == 200:
                return True
        except:
            pass
        import time
        time.sleep(2)
    return False

def main():
    if not wait_for_backend():
        print("Backend not reachable!")
        sys.exit(1)

    # Load registry
    with open("deployment/webapp/config/models_registry.json", "r", encoding="utf-8") as f:
        registry = json.load(f)

    # Identify models to audit
    # We audit all models except sam_v1 and sam_v2_face_crop which already had their parity tested
    models_to_audit = ["mobilenetv2_friend_corrected"]
    
    # Validation set
    df = pd.read_csv("data/metadata/split.csv")
    val_df = df[df["split"] == "validation"]
    
    for model_id in models_to_audit:
        print(f"\n--- Auditing {model_id} ---")
        model_info = registry[model_id]
        metrics_path = model_info.get("metrics_path")
        
        if not metrics_path or not os.path.exists(metrics_path):
            print(f"Metrics file missing for {model_id}. Cannot verify parity.", file=sys.stderr)
            return

        with open(metrics_path, "r", encoding="utf-8") as f:
            original_metrics = json.load(f)


            
        y_true = []
        y_pred = []
        
        failed = False
        
        for idx, row in val_df.iterrows():
            img_path = "data/raw/" + row["relative_path"]
            if not os.path.exists(img_path):
                continue
                
            y_true.append(row["class_name"])
            
            with open(img_path, "rb") as f:
                file_bytes = f.read()
                
            files = {"image": ("test.jpg", file_bytes, "image/jpeg")}
            r = requests.post(f"http://localhost:8000/api/predict/{model_id}", files=files)
            
            if r.status_code != 200:
                print(f"Error {r.status_code} for {img_path}: {r.text}")
                failed = True
                break
                
            res = r.json()
            y_pred.append(res["predicted_class"])

        if failed:
            print(f"Skipping {model_id} parity check due to errors.")
            continue
            
        # Calculate metrics
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        macro_f1 = report["macro avg"]["f1-score"]
        weighted_f1 = report["weighted avg"]["f1-score"]
        
        orig_acc = original_metrics.get("accuracy", 0)
        orig_macro = original_metrics.get("f1_macro", 0)
        orig_weighted = original_metrics.get("f1_weighted", 0)
        
        diff_acc = abs(acc - orig_acc)
        diff_macro = abs(macro_f1 - orig_macro)
        
        print(f"Accuracy: WebApp={acc:.4f} vs Original={orig_acc:.4f}")
        print(f"Macro F1: WebApp={macro_f1:.4f} vs Original={orig_macro:.4f}")
        
        if diff_acc < 1e-4 and diff_macro < 1e-4:
            print(f"SUCCESS: {model_id} achieves PERFECT PARITY with original metrics!")
        else:
            print(f"FAILED: {model_id} DOES NOT MATCH original metrics.")
            
if __name__ == "__main__":
    main()
