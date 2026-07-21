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
from mtcnn import MTCNN
from scipy.stats import entropy

def get_soft_mask(shape, box):
    # Create a soft mask around the bounding box
    h, w = shape[:2]
    x, y, bw, bh = box
    
    # Calculate center and axes for an ellipse
    center = (int(x + bw/2), int(y + bh/2))
    axes = (int(bw * 0.7), int(bh * 0.7)) # Slightly larger than the box
    
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    
    # Blur the mask significantly for a smooth transition
    ksize = int(min(bw, bh) * 0.5)
    if ksize % 2 == 0:
        ksize += 1
    mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)
    
    return np.expand_dims(mask, axis=-1)

def apply_translation(img, percent_x, percent_y):
    h, w = img.shape[:2]
    tx = w * percent_x
    ty = h * percent_y
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    # REFLECT padding for translated areas
    shifted = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return shifted

def eval_pipeline(model, img_rgb):
    # Returns (class_id, probabilities, entropy)
    img_tf = tf.image.resize(img_rgb, (224, 224), method="bilinear", antialias=False).numpy()
    x = np.expand_dims(img_tf, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x, verbose=0)[0]
    return int(np.argmax(preds)), preds.tolist(), float(entropy(preds))

def calculate_metrics(true_labels, pred_labels, classes):
    acc = accuracy_score(true_labels, pred_labels)
    f1_mac = f1_score(true_labels, pred_labels, average='macro')
    bacc = balanced_accuracy_score(true_labels, pred_labels)
    recalls = recall_score(true_labels, pred_labels, average=None)
    
    return {
        "Accuracy": acc,
        "F1 macro": f1_mac,
        "Balanced Accuracy": bacc,
        "Recall Minimo": np.min(recalls),
        "Recall Afro": recalls[0],
        "Recall Euro": recalls[1],
        "Recall Indig": recalls[2],
        "Recall Mesti": recalls[3]
    }

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop/context_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("Cargando modelo y detector...")
    model = load_model(base_dir / "models/cnn/experiments/sam/selected_model/sam_selected.keras")
    detector = MTCNN()
    
    manifest_df = pd.read_csv(base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv")
    val_manifest = manifest_df[(manifest_df['split'] == 'validation') & (manifest_df['detection_status'] == 'Válido')]
    
    classes = ['Afro-ecuadorians', 'European descendants', 'Indigenous', 'Mestizos']
    class_indices = {cls: idx for idx, cls in enumerate(classes)}
    
    conditions = ["A_Original", "B_Crop", "C_BlurBg", "D_NeutralBg", "E_Shift+5", "F_Shift-5"]
    
    true_labels = []
    preds_dict = {cond: [] for cond in conditions}
    probs_dict = {cond: [] for cond in conditions}
    entropies_dict = {cond: [] for cond in conditions}
    
    print("Iniciando evaluación de contexto en 64 imágenes...")
    
    for idx, row in val_manifest.iterrows():
        cls_name = row['clase']
        true_labels.append(class_indices[cls_name])
        
        orig_img_path = base_dir / row['source_path']
        img_bgr = cv2.imread(str(orig_img_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        faces = detector.detect_faces(img_rgb)
        if not faces:
            # Fallback to center crop mask
            h, w = img_rgb.shape[:2]
            box = [int(w*0.3), int(h*0.3), int(w*0.4), int(h*0.4)]
        else:
            faces.sort(key=lambda x: x['box'][2]*x['box'][3], reverse=True)
            box = faces[0]['box']
            
        # A: Original
        c_a, p_a, e_a = eval_pipeline(model, img_rgb)
        preds_dict["A_Original"].append(c_a)
        probs_dict["A_Original"].append(p_a)
        entropies_dict["A_Original"].append(e_a)
        
        # B: Crop (Using the saved crop for exactness)
        crop_path = base_dir / "data/processed/sam_v2_face_crop" / row['crop_path']
        crop_bgr = cv2.imread(str(crop_path))
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        c_b, p_b, e_b = eval_pipeline(model, crop_rgb)
        preds_dict["B_Crop"].append(c_b)
        probs_dict["B_Crop"].append(p_b)
        entropies_dict["B_Crop"].append(e_b)
        
        # Soft Mask Generation
        soft_mask = get_soft_mask(img_rgb.shape, box)
        
        # C: Blur Background
        blurred = cv2.GaussianBlur(img_rgb, (51, 51), 0)
        img_c = (img_rgb * soft_mask + blurred * (1 - soft_mask)).astype(np.uint8)
        c_c, p_c, e_c = eval_pipeline(model, img_c)
        preds_dict["C_BlurBg"].append(c_c)
        probs_dict["C_BlurBg"].append(p_c)
        entropies_dict["C_BlurBg"].append(e_c)
        
        # D: Neutral Background (128, 128, 128)
        neutral = np.full(img_rgb.shape, 128, dtype=np.uint8)
        img_d = (img_rgb * soft_mask + neutral * (1 - soft_mask)).astype(np.uint8)
        c_d, p_d, e_d = eval_pipeline(model, img_d)
        preds_dict["D_NeutralBg"].append(c_d)
        probs_dict["D_NeutralBg"].append(p_d)
        entropies_dict["D_NeutralBg"].append(e_d)
        
        # E: Shift +5%
        img_e = apply_translation(img_rgb, 0.05, 0.05)
        c_e, p_e, e_e = eval_pipeline(model, img_e)
        preds_dict["E_Shift+5"].append(c_e)
        probs_dict["E_Shift+5"].append(p_e)
        entropies_dict["E_Shift+5"].append(e_e)
        
        # F: Shift -5%
        img_f = apply_translation(img_rgb, -0.05, -0.05)
        c_f, p_f, e_f = eval_pipeline(model, img_f)
        preds_dict["F_Shift-5"].append(c_f)
        probs_dict["F_Shift-5"].append(p_f)
        entropies_dict["F_Shift-5"].append(e_f)
        
    print("Calculando métricas finales...")
    summary = []
    
    # Original baseline
    orig_preds = preds_dict["A_Original"]
    orig_probs = probs_dict["A_Original"]
    
    for cond in conditions:
        metrics = calculate_metrics(true_labels, preds_dict[cond], classes)
        
        changed = np.sum(np.array(preds_dict[cond]) != np.array(orig_preds)) / len(orig_preds)
        
        dist_vec = [np.linalg.norm(np.array(probs_dict[cond][i]) - np.array(orig_probs[i])) for i in range(len(orig_probs))]
        mean_dist = np.mean(dist_vec)
        mean_ent = np.mean(entropies_dict[cond])
        
        metrics.update({
            "Condicion": cond,
            "% Cambios vs Orig": changed,
            "Distancia media probs": mean_dist,
            "Entropia media": mean_ent
        })
        summary.append(metrics)
        
        # Save Confusion Matrix
        cm = confusion_matrix(true_labels, preds_dict[cond])
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
        plt.title(f"SAM v1 - {cond}")
        plt.ylabel('True')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(out_dir / f"cm_{cond}.png")
        plt.close()
        
    summary_df = pd.DataFrame(summary)
    cols = ["Condicion", "Accuracy", "F1 macro", "Balanced Accuracy", "Recall Minimo", 
            "% Cambios vs Orig", "Distancia media probs", "Entropia media"] + \
            [c for c in summary_df.columns if "Recall " in c and "Minimo" not in c]
    summary_df = summary_df[cols]
    
    summary_df.to_csv(out_dir / "context_robustness_metrics.csv", index=False)
    print("Prueba controlada de contexto completada.")

if __name__ == "__main__":
    main()
