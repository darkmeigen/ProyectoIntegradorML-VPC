import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input
import cv2

def eval_pipeline(model, df, images_dir):
    true_labels = []
    pred_labels = []
    
    classes = ['Afro-ecuadorians', 'European descendants', 'Indigenous', 'Mestizos']
    class_indices = {cls: idx for idx, cls in enumerate(classes)}
    
    for _, row in df.iterrows():
        cls_name = row['class_name']
        true_labels.append(class_indices[cls_name])
        
        img_path = images_dir / row['relative_path']
        img_arr = cv2.imread(str(img_path))
        img_arr = cv2.cvtColor(img_arr, cv2.COLOR_BGR2RGB)
        img_arr = tf.image.resize(img_arr, (224, 224), method="bilinear", antialias=False).numpy()
            
        x = np.expand_dims(img_arr, axis=0)
        x = preprocess_input(x)
        
        preds = model.predict(x, verbose=0)[0]
        pred_labels.append(np.argmax(preds))
        
    return true_labels, pred_labels, classes

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop/comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_df = pd.read_csv(base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv")
    val_manifest = manifest_df[(manifest_df['split'] == 'validation') & (manifest_df['detection_status'] == 'Válido')].copy()
    val_manifest['relative_path'] = val_manifest['crop_path']
    val_manifest['class_name'] = val_manifest['clase']
    
    seeds = [42, 52, 62]
    results = []
    cms = {}
    
    for seed in seeds:
        print(f"Evaluando Seed {seed}...")
        model_path = base_dir / f"results/cnn/experiments/sam_v2_face_crop/seed_{seed}/stage_2_best.keras"
        model = load_model(model_path)
        
        true_labels, pred_labels, classes = eval_pipeline(model, val_manifest, base_dir / "data/processed/sam_v2_face_crop")
        
        f1_mac = f1_score(true_labels, pred_labels, average='macro')
        bacc = balanced_accuracy_score(true_labels, pred_labels)
        recalls = recall_score(true_labels, pred_labels, average=None)
        min_rec = np.min(recalls)
        acc = accuracy_score(true_labels, pred_labels)
        
        results.append({
            "Seed": seed,
            "F1 macro": f1_mac,
            "Balanced Accuracy": bacc,
            "Recall Minimo": min_rec,
            "Accuracy": acc,
            "Recall Afro": recalls[0],
            "Recall Euro": recalls[1],
            "Recall Indig": recalls[2],
            "Recall Mesti": recalls[3]
        })
        
        cm = confusion_matrix(true_labels, pred_labels)
        cms[seed] = cm
        
    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "sam_v2_seeds_results.csv", index=False)
    
    avg_f1 = results_df["F1 macro"].mean()
    avg_bacc = results_df["Balanced Accuracy"].mean()
    avg_min_rec = results_df["Recall Minimo"].mean()
    avg_acc = results_df["Accuracy"].mean()
    
    std_f1 = results_df["F1 macro"].std()
    
    # SAM v1 Baseline (given by user)
    # Promedio: F1=0.5725, BAcc=0.6706, MinRec=0.4682, Acc=0.6041
    # Mejor seed: F1=0.5953, BAcc=0.6845, MinRec=0.4286, Acc=0.6406
    best_idx = results_df["F1 macro"].idxmax()
    best_seed = results_df.loc[best_idx, "Seed"]
    
    comparison = pd.DataFrame([
        {
            "Modelo": "SAM v1 (Baseline - Avg)",
            "F1 macro": 0.5725,
            "Balanced Accuracy": 0.6706,
            "Recall Minimo": 0.4682,
            "Accuracy": 0.6041
        },
        {
            "Modelo": "SAM v2 Face Crop (Avg)",
            "F1 macro": avg_f1,
            "Balanced Accuracy": avg_bacc,
            "Recall Minimo": avg_min_rec,
            "Accuracy": avg_acc
        },
        {
            "Modelo": "SAM v1 (Baseline - Best)",
            "F1 macro": 0.5953,
            "Balanced Accuracy": 0.6845,
            "Recall Minimo": 0.4286,
            "Accuracy": 0.6406
        },
        {
            "Modelo": f"SAM v2 Face Crop (Best Seed {best_seed})",
            "F1 macro": results_df.loc[best_idx, "F1 macro"],
            "Balanced Accuracy": results_df.loc[best_idx, "Balanced Accuracy"],
            "Recall Minimo": results_df.loc[best_idx, "Recall Minimo"],
            "Accuracy": results_df.loc[best_idx, "Accuracy"]
        }
    ])
    
    comparison.to_csv(out_dir / "sam_v1_vs_v2_comparison.csv", index=False)
    
    # Save best CM
    plt.figure(figsize=(8,6))
    sns.heatmap(cms[best_seed], annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f"SAM v2 Face Crop - Best Seed {best_seed}")
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(out_dir / "best_seed_confusion_matrix.png")
    plt.close()
    
    print(results_df)
    print("\n--- COMPARACION ---")
    print(comparison)

if __name__ == "__main__":
    main()
