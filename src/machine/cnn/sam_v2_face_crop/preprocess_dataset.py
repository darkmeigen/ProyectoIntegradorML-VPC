import os
import cv2
import json
import hashlib
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from mtcnn import MTCNN

def compute_sha256(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def get_square_bbox_with_padding(img_shape, box, margin_ratio=0.20):
    img_h, img_w = img_shape[:2]
    x, y, w, h = box
    
    cx = x + w / 2
    cy = y + h / 2
    
    max_side = max(w, h)
    side_length = int(max_side * (1 + margin_ratio * 2))
    half_side = side_length // 2
    
    x1 = int(cx - half_side)
    y1 = int(cy - half_side)
    x2 = int(cx + half_side)
    y2 = int(cy + half_side)
    
    pad_top = max(0, -y1)
    pad_bottom = max(0, y2 - img_h)
    pad_left = max(0, -x1)
    pad_right = max(0, x2 - img_w)
    
    x1_clamped = max(0, x1)
    y1_clamped = max(0, y1)
    x2_clamped = min(img_w, x2)
    y2_clamped = min(img_h, y2)
    
    return {
        "box_coords": (x1_clamped, y1_clamped, x2_clamped, y2_clamped),
        "padding": (pad_top, pad_bottom, pad_left, pad_right),
        "target_size": side_length
    }

def main():
    start_time_total = time.time()
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    out_dir = base_dir / "data/processed/sam_v2_face_crop"
    
    for split in ['train', 'validation']:
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        
    split_df = pd.read_csv(base_dir / "data/metadata/split.csv")
    train_val_df = split_df[split_df['split'].isin(['train', 'validation'])]
    
    import tensorflow as tf
    import logging
    tf.get_logger().setLevel(logging.ERROR)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    
    detector = MTCNN()
    
    manifest_rows = []
    
    # Stratified gallery selection: 10 per class from train
    train_df = train_val_df[train_val_df['split'] == 'train']
    gallery_targets = {}
    for cls in train_df['class_name'].unique():
        gallery_targets[cls] = train_df[train_df['class_name'] == cls].sample(10, random_state=42)['image_id'].tolist()
        
    gallery_data = []
    detection_times = []
    
    print("Iniciando preprocesamiento y generación de caché...")
    
    for idx, row in train_val_df.iterrows():
        if idx % 10 == 0:
            print(f"Procesando {idx}/{len(train_val_df)} imágenes...")
            
        img_id = row['image_id']
        split = row['split']
        cls_name = row['class_name']
        source_path = base_dir / "data/raw" / row['relative_path']
        
        manifest_row = {
            "image_id": img_id,
            "split": split,
            "clase": cls_name,
            "source_path": str(source_path),
            "crop_path": "",
            "detector": "MTCNN",
            "detector_version": "1.0.0",
            "detection_confidence": None,
            "original_width": None,
            "original_height": None,
            "bbox_x": None,
            "bbox_y": None,
            "bbox_width": None,
            "bbox_height": None,
            "margin_percentage": 20,
            "padding_mode": "REFLECT",
            "face_area_ratio": None,
            "detection_status": "Válido",
            "rejection_reason": "",
            "source_sha256": compute_sha256(source_path),
            "crop_sha256": ""
        }
        
        img = cv2.imread(str(source_path))
        if img is None:
            manifest_row["detection_status"] = "Rechazado"
            manifest_row["rejection_reason"] = "Error de lectura"
            manifest_rows.append(manifest_row)
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        manifest_row["original_width"] = img.shape[1]
        manifest_row["original_height"] = img.shape[0]
        
        t0 = time.time()
        faces = detector.detect_faces(img_rgb)
        t1 = time.time()
        detection_times.append(t1 - t0)
        
        if len(faces) == 0:
            manifest_row["detection_status"] = "Rechazado"
            manifest_row["rejection_reason"] = "Ningún rostro"
            manifest_rows.append(manifest_row)
            continue
        elif len(faces) > 1:
            manifest_row["detection_status"] = "Rechazado"
            manifest_row["rejection_reason"] = "Múltiples rostros"
            manifest_rows.append(manifest_row)
            continue
            
        face = faces[0]
        box = face['box']
        conf = face['confidence']
        
        if box[2] <= 0 or box[3] <= 0:
            manifest_row["detection_status"] = "Rechazado"
            manifest_row["rejection_reason"] = "Bounding box inválido"
            manifest_rows.append(manifest_row)
            continue
            
        face_area = box[2] * box[3]
        img_area = img.shape[0] * img.shape[1]
        percentage = (face_area / img_area) * 100
        
        if percentage < 2.0:
            manifest_row["detection_status"] = "Rechazado"
            manifest_row["rejection_reason"] = "Rostro demasiado pequeño"
            manifest_rows.append(manifest_row)
            continue
            
        manifest_row["bbox_x"] = box[0]
        manifest_row["bbox_y"] = box[1]
        manifest_row["bbox_width"] = box[2]
        manifest_row["bbox_height"] = box[3]
        manifest_row["detection_confidence"] = conf
        manifest_row["face_area_ratio"] = percentage
        
        # Crop logic
        crop_info = get_square_bbox_with_padding(img.shape, box, margin_ratio=0.20)
        x1, y1, x2, y2 = crop_info["box_coords"]
        pt, pb, pl, pr = crop_info["padding"]
        
        cropped = img_rgb[y1:y2, x1:x2]
        if pt > 0 or pb > 0 or pl > 0 or pr > 0:
            # Using REFLECT
            try:
                cropped = cv2.copyMakeBorder(cropped, pt, pb, pl, pr, cv2.BORDER_REFLECT)
            except Exception:
                cropped = cv2.copyMakeBorder(cropped, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
                manifest_row["padding_mode"] = "REPLICATE_FALLBACK"
                
        final_224 = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_LINEAR) # equivalent to tf bilinear
        
        # Save crop
        crop_filename = f"{img_id}.png"
        crop_rel_path = f"{split}/{cls_name}/{crop_filename}"
        crop_full_path = out_dir / split / cls_name / crop_filename
        (out_dir / split / cls_name).mkdir(parents=True, exist_ok=True)
        
        # Convert back to BGR for cv2.imwrite
        final_bgr = cv2.cvtColor(final_224, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(crop_full_path), final_bgr)
        
        manifest_row["crop_path"] = crop_rel_path
        manifest_row["crop_sha256"] = compute_sha256(crop_full_path)
        
        manifest_rows.append(manifest_row)
        
        # Check if in gallery targets
        if split == 'train' and img_id in gallery_targets[cls_name]:
            # For gallery: Original with bbox, square crop, final 224
            img_with_box = img_rgb.copy()
            cv2.rectangle(img_with_box, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), (0, 255, 0), 4)
            
            gallery_data.append({
                "class_name": cls_name,
                "orig_box": img_with_box,
                "square_crop": cropped,
                "final_224": final_224,
                "conf": conf,
                "perc": percentage
            })
            
    # Save manifest
    pd.DataFrame(manifest_rows).to_csv(out_dir / "crop_manifest.csv", index=False)
    
    # Save timing stats
    time_total = time.time() - start_time_total
    time_avg = np.mean(detection_times) if detection_times else 0
    with open(out_dir / "timing_stats.json", "w") as f:
        json.dump({
            "total_time_s": time_total,
            "avg_detection_time_ms": time_avg * 1000,
            "total_images": len(train_val_df)
        }, f, indent=4)
        
    print(f"Caché generado. Tiempo total: {time_total:.2f} s. Promedio detección: {time_avg*1000:.2f} ms")
    
    # Generate gallery
    print("Generando galería estratificada...")
    
    # 4 classes * 10 images = 40 rows. Each row: Orig+Bbox, Square Crop, Final 224
    # Let's create a figure with 4 columns (Class, Orig, Crop, Final) and 40 rows
    # It might be too tall. Let's make one gallery per class.
    
    for cls in gallery_targets.keys():
        cls_data = [d for d in gallery_data if d["class_name"] == cls]
        fig, axes = plt.subplots(10, 3, figsize=(10, 30))
        fig.suptitle(f"Galería SAM v2 Face Crop - {cls}", fontsize=16)
        
        for i, d in enumerate(cls_data):
            # Col 0: Original + BBox
            axes[i, 0].imshow(d["orig_box"])
            axes[i, 0].set_title(f"Conf: {d['conf']:.2f} | Area: {d['perc']:.1f}%")
            axes[i, 0].axis('off')
            
            # Col 1: Square Crop
            axes[i, 1].imshow(d["square_crop"])
            axes[i, 1].set_title("Recorte Cuadrado (Reflect)")
            axes[i, 1].axis('off')
            
            # Col 2: Final 224
            axes[i, 2].imshow(d["final_224"])
            axes[i, 2].set_title("224x224")
            axes[i, 2].axis('off')
            
        plt.tight_layout()
        cls_safe = cls.replace(" ", "_")
        plt.savefig(str(out_dir / f"gallery_{cls_safe}.png"))
        plt.close()
        
    print("Galerías generadas.")

if __name__ == "__main__":
    main()
