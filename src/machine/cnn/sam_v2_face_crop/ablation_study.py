import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, balanced_accuracy_score, recall_score
from scipy.stats import entropy
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import cv2

def eval_pipeline(model, df, images_dir, use_tf_resize=False):
    # This evaluates the model on a given dataframe and image directory
    true_labels = []
    pred_labels = []
    pred_probs = []
    
    classes = ['Afro-ecuadorians', 'European descendants', 'Indigenous', 'Mestizos']
    class_indices = {cls: idx for idx, cls in enumerate(classes)}
    
    for _, row in df.iterrows():
        cls_name = row['class_name']
        true_labels.append(class_indices[cls_name])
        
        # Load image
        img_path = images_dir / row['relative_path']
        if not use_tf_resize:
            # Historical pipeline for Condition A (load_img with target_size)
            img = load_img(img_path, target_size=(224, 224))
            img_arr = img_to_array(img)
        else:
            # For crops they are already 224x224 but just in case
            img_arr = cv2.imread(str(img_path))
            img_arr = cv2.cvtColor(img_arr, cv2.COLOR_BGR2RGB)
            img_arr = tf.image.resize(img_arr, (224, 224), method="bilinear", antialias=False).numpy()
            
        x = np.expand_dims(img_arr, axis=0)
        x = preprocess_input(x)
        
        preds = model.predict(x, verbose=0)[0]
        pred_probs.append(preds.tolist())
        pred_labels.append(np.argmax(preds))
        
    return true_labels, pred_labels, pred_probs, classes

def calculate_metrics(true_labels, pred_labels, pred_probs, classes):
    acc = accuracy_score(true_labels, pred_labels)
    f1_mac = f1_score(true_labels, pred_labels, average='macro')
    bacc = balanced_accuracy_score(true_labels, pred_labels)
    recalls = recall_score(true_labels, pred_labels, average=None)
    min_rec = np.min(recalls)
    
    cm = confusion_matrix(true_labels, pred_labels)
    
    pred_dist = np.bincount(pred_labels, minlength=len(classes))
    pred_dist_dict = {classes[i]: int(pred_dist[i]) for i in range(len(classes))}
    
    recalls_dict = {classes[i]: float(recalls[i]) for i in range(len(classes))}
    
    entropies = [entropy(p) for p in pred_probs]
    mean_entropy = float(np.mean(entropies))
    
    return {
        "Accuracy": float(acc),
        "F1 macro": float(f1_mac),
        "Balanced Accuracy": float(bacc),
        "Recall minimo": float(min_rec),
        "Recall por clase": recalls_dict,
        "Distribucion de predicciones": pred_dist_dict,
        "Entropia media": mean_entropy
    }, cm

def save_cm(cm, classes, path, title):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop/ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = base_dir / "models/cnn/experiments/sam/selected_model/sam_selected.keras"
    print(f"Cargando modelo original: {model_path}")
    model = load_model(model_path)
    
    split_df = pd.read_csv(base_dir / "data/metadata/split.csv")
    val_df = split_df[split_df['split'] == 'validation']
    
    # We must only evaluate on the 64 images that are valid!
    manifest_df = pd.read_csv(base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv")
    valid_val_manifest = manifest_df[(manifest_df['split'] == 'validation') & (manifest_df['detection_status'] == 'Válido')]
    
    valid_image_ids = valid_val_manifest['image_id'].tolist()
    
    val_df_historical = val_df[val_df['image_id'].isin(valid_image_ids)].copy()
    
    # Condition A: Original
    print("Evaluando Condición A: Imágenes originales completas...")
    true_A, pred_A, probs_A, classes = eval_pipeline(
        model, val_df_historical, base_dir / "data/raw", use_tf_resize=False)
    metrics_A, cm_A = calculate_metrics(true_A, pred_A, probs_A, classes)
    
    # Condition B: Cropped
    print("Evaluando Condición B: Recortes faciales...")
    # modify paths for valid_val_manifest to point to relative crop paths
    valid_val_manifest_eval = valid_val_manifest.copy()
    valid_val_manifest_eval['relative_path'] = valid_val_manifest_eval['crop_path']
    valid_val_manifest_eval['class_name'] = valid_val_manifest_eval['clase']
    
    true_B, pred_B, probs_B, classes = eval_pipeline(
        model, valid_val_manifest_eval, base_dir / "data/processed/sam_v2_face_crop", use_tf_resize=False)
    metrics_B, cm_B = calculate_metrics(true_B, pred_B, probs_B, classes)
    
    # Save JSONs
    with open(out_dir / "sam_v1_original_validation.json", "w") as f:
        json.dump(metrics_A, f, indent=4)
    with open(out_dir / "sam_v1_cropped_validation.json", "w") as f:
        json.dump(metrics_B, f, indent=4)
        
    # Save CMs
    save_cm(cm_A, classes, cm_dir / "original_validation.png", "SAM v1 on Original Full Images")
    save_cm(cm_B, classes, cm_dir / "cropped_validation.png", "SAM v1 on Face Crops")
    
    # Save Comparison CSV
    comp_df = pd.DataFrame([
        {"Metrica": "Accuracy", "Original": metrics_A["Accuracy"], "Recortes": metrics_B["Accuracy"]},
        {"Metrica": "F1 macro", "Original": metrics_A["F1 macro"], "Recortes": metrics_B["F1 macro"]},
        {"Metrica": "Balanced Accuracy", "Original": metrics_A["Balanced Accuracy"], "Recortes": metrics_B["Balanced Accuracy"]},
        {"Metrica": "Recall minimo", "Original": metrics_A["Recall minimo"], "Recortes": metrics_B["Recall minimo"]},
        {"Metrica": "Entropia media", "Original": metrics_A["Entropia media"], "Recortes": metrics_B["Entropia media"]},
    ])
    comp_df.to_csv(out_dir / "comparison.csv", index=False)
    
    print("Ablación completada y guardada.")

if __name__ == "__main__":
    main()
