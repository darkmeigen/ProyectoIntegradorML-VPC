import os
import json
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import entropy
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input
from mtcnn import MTCNN

def get_crop(img, box, margin=0.20):
    h, w, _ = img.shape
    x, y, bw, bh = box
    
    # Calculate margin pixels
    mx = int(bw * margin)
    my = int(bh * margin)
    
    # Compute coordinates with margin
    x1 = x - mx
    y1 = y - my
    x2 = x + bw + mx
    y2 = y + bh + my
    
    # Check boundaries for padding
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)
    
    # Adjust coordinates to image bounds for extraction
    x1_safe = max(0, x1)
    y1_safe = max(0, y1)
    x2_safe = min(w, x2)
    y2_safe = min(h, y2)
    
    # Extract
    crop = img[y1_safe:y2_safe, x1_safe:x2_safe]
    
    # Apply padding if needed (REFLECT)
    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT)
        
    return crop

def predict(model, img_arr):
    t0 = time.time()
    x = np.expand_dims(img_arr, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x, verbose=0)[0]
    t1 = time.time()
    
    probs = [float(p) for p in preds]
    ent = float(entropy(probs))
    sorted_probs = sorted(probs, reverse=True)
    margin = sorted_probs[0] - sorted_probs[1]
    pred_idx = int(np.argmax(preds))
    classes = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
    
    return {
        "class_name": classes[pred_idx],
        "class_id": pred_idx,
        "probabilities": probs,
        "entropy": ent,
        "margin": margin,
        "inference_time_s": t1 - t0
    }

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    ext_dir = base_dir / "deployment/webapp/audits/sam_inference/external"
    out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop/external_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("Cargando Modelos...")
    model_v1 = load_model(base_dir / "models/cnn/experiments/sam/selected_model/sam_selected.keras")
    model_v2 = load_model(base_dir / "results/cnn/experiments/sam_v2_face_crop/seed_62/stage_2_best.keras")
    detector = MTCNN()
    
    results = []
    
    image_files = list(ext_dir.glob("*.jpg")) + list(ext_dir.glob("*.jpeg")) + list(ext_dir.glob("*.png"))
    
    for img_path in image_files:
        print(f"Procesando {img_path.name}...")
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Condition A: Full Image (SAM v1)
        # Using exact original pipeline: Pillow resize/load_img equivalent -> resize to 224x224
        img_a = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_NEAREST) # Wait, standard tf resize or cv2? We used tf.keras.utils.load_img target_size=(224,224).
        img_a_tf = tf.image.resize(img_rgb, (224, 224), method="bilinear", antialias=False).numpy() 
        # Actually, original pipeline usually uses load_img which maps to PIL NEAREST or BILINEAR. We'll use tf bilinear for consistency or just PIL. Let's use tf bilinear.
        
        res_a = predict(model_v1, img_a_tf)
        
        # Detect Face
        faces = detector.detect_faces(img_rgb)
        if not faces:
            print(f"  No se detectó rostro en {img_path.name}")
            continue
            
        # Select biggest face
        faces.sort(key=lambda x: x['box'][2]*x['box'][3], reverse=True)
        face = faces[0]
        box = face['box']
        
        # Crop with 20% margin and REFLECT padding
        crop = get_crop(img_rgb, box, margin=0.20)
        
        # Resize using tf.image.resize bilinear
        crop_resized = tf.image.resize(crop, (224, 224), method="bilinear", antialias=False).numpy()
        
        # Condition B: SAM v1 on Crop
        res_b = predict(model_v1, crop_resized)
        
        # Condition C: SAM v2 on Crop
        res_c = predict(model_v2, crop_resized)
        
        # Distance vectors
        dist_ab = np.linalg.norm(np.array(res_a['probabilities']) - np.array(res_b['probabilities']))
        dist_bc = np.linalg.norm(np.array(res_b['probabilities']) - np.array(res_c['probabilities']))
        
        changed_a_b = (res_a['class_id'] != res_b['class_id'])
        changed_b_c = (res_b['class_id'] != res_c['class_id'])
        
        results.append({
            "file_name": img_path.name,
            "A_SAM_v1_Full": res_a,
            "B_SAM_v1_Crop": res_b,
            "C_SAM_v2_Crop": res_c,
            "Distance_v1Full_v1Crop": float(dist_ab),
            "Distance_v1Crop_v2Crop": float(dist_bc),
            "Changed_Full_to_Crop": changed_a_b,
            "Changed_v1_to_v2": changed_b_c
        })
        
        # Save visualization
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original with BB
        img_bb = img_rgb.copy()
        cv2.rectangle(img_bb, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), (0, 255, 0), 3)
        axs[0].imshow(img_bb)
        axs[0].set_title(f"A. Original + BB\nPred: {res_a['class_name']}\nMaxP: {max(res_a['probabilities']):.2f}")
        axs[0].axis('off')
        
        # Crop (Condition B & C use the same crop)
        axs[1].imshow(crop_resized.astype(np.uint8))
        axs[1].set_title(f"B. Crop -> SAM v1\nPred: {res_b['class_name']}\nMaxP: {max(res_b['probabilities']):.2f}")
        axs[1].axis('off')
        
        axs[2].imshow(crop_resized.astype(np.uint8))
        axs[2].set_title(f"C. Crop -> SAM v2\nPred: {res_c['class_name']}\nMaxP: {max(res_c['probabilities']):.2f}")
        axs[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(out_dir / f"{img_path.stem}_comparison.png")
        plt.close()
        
    # Consistency output
    report = {
        "consistency_status": "not_computable",
        "consistency_reason": "Se requiere un mínimo de dos fotografías de la misma persona o grupo para medir cambios de clase y estabilidad.",
        "evaluations": results
    }
    
    with open(out_dir / "external_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
        
    print("Prueba Cualitativa Externa finalizada.")

if __name__ == "__main__":
    main()
