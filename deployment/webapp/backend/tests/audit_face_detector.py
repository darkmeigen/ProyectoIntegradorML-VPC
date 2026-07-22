import os
import cv2
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from mtcnn import MTCNN

def get_square_bbox_with_padding(img_shape, box, margin_ratio=0.25):
    img_h, img_w = img_shape[:2]
    x, y, w, h = box
    
    # Calculate center
    cx = x + w / 2
    cy = y + h / 2
    
    # Calculate side length with margin
    max_side = max(w, h)
    side_length = int(max_side * (1 + margin_ratio * 2))
    half_side = side_length // 2
    
    # Calculate new box coordinates
    x1 = int(cx - half_side)
    y1 = int(cy - half_side)
    x2 = int(cx + half_side)
    y2 = int(cy + half_side)
    
    # Calculate padding needed
    pad_top = max(0, -y1)
    pad_bottom = max(0, y2 - img_h)
    pad_left = max(0, -x1)
    pad_right = max(0, x2 - img_w)
    
    # Constrain coordinates to image boundaries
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
    base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[4]))
    split_df = pd.read_csv(base_dir / "data/metadata/split.csv")
    train_val_df = split_df[split_df['split'].isin(['train', 'validation'])]
    
    detector = MTCNN()
    
    audit_results = []
    gallery_images = []
    
    stats = {
        "train": {"valid": {c: 0 for c in train_val_df['class_name'].unique()}, "rejected": {c: 0 for c in train_val_df['class_name'].unique()}},
        "validation": {"valid": {c: 0 for c in train_val_df['class_name'].unique()}, "rejected": {c: 0 for c in train_val_df['class_name'].unique()}}
    }
    
    print("Iniciando auditoria de MTCNN en Train y Validation...")
    
    for idx, row in train_val_df.iterrows():
        if idx % 10 == 0:
            print(f"Procesando {idx}/{len(train_val_df)} imÃ¡genes...")
        img_path = base_dir / "data/raw" / row['relative_path']
        img = cv2.imread(str(img_path))
        if img is None:
            stats[row['split']]['rejected'][row['class_name']] += 1
            audit_results.append({"image_id": row['image_id'], "status": "Error de lectura"})
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        faces = detector.detect_faces(img_rgb)
        
        if len(faces) == 0:
            stats[row['split']]['rejected'][row['class_name']] += 1
            audit_results.append({"image_id": row['image_id'], "status": "NingÃºn rostro", "class_name": row['class_name']})
        elif len(faces) > 1:
            stats[row['split']]['rejected'][row['class_name']] += 1
            audit_results.append({"image_id": row['image_id'], "status": "MÃºltiples rostros", "class_name": row['class_name']})
        else:
            face = faces[0]
            box = face['box']
            conf = face['confidence']
            
            # Check bounding box validity
            if box[2] <= 0 or box[3] <= 0:
                stats[row['split']]['rejected'][row['class_name']] += 1
                audit_results.append({"image_id": row['image_id'], "status": "Bounding box invÃ¡lido"})
                continue
                
            face_area = box[2] * box[3]
            img_area = img.shape[0] * img.shape[1]
            percentage = (face_area / img_area) * 100
            
            if percentage < 2.0: # Arbitrary small face threshold
                stats[row['split']]['rejected'][row['class_name']] += 1
                audit_results.append({"image_id": row['image_id'], "status": "Rostro demasiado pequeÃ±o"})
                continue
                
            stats[row['split']]['valid'][row['class_name']] += 1
            
            # Process for gallery
            if len(gallery_images) < 16:
                crop_info = get_square_bbox_with_padding(img.shape, box, margin_ratio=0.25)
                x1, y1, x2, y2 = crop_info["box_coords"]
                pt, pb, pl, pr = crop_info["padding"]
                
                cropped = img_rgb[y1:y2, x1:x2]
                if pt > 0 or pb > 0 or pl > 0 or pr > 0:
                    cropped = cv2.copyMakeBorder(cropped, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=[0, 0, 0])
                
                cropped = cv2.resize(cropped, (224, 224))
                gallery_images.append((cropped, row['class_name']))
                
            audit_results.append({
                "image_id": row['image_id'], 
                "status": "VÃ¡lido",
                "box": box,
                "confidence": conf,
                "img_size": list(img.shape[:2]),
                "face_percentage": percentage,
                "class_name": row['class_name']
            })
            
    # Save audit results
    out_dir = base_dir / "models/cnn/experiments/sam_v2_face_crop"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with open(out_dir / "mtcnn_audit.json", "w") as f:
        json.dump(stats, f, indent=4)
        
    print(json.dumps(stats, indent=4))
        
    # Generate gallery
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for i, (img, cls_name) in enumerate(gallery_images):
        ax = axes[i // 4, i % 4]
        ax.imshow(img)
        ax.set_title(cls_name[:10])
        ax.axis('off')
    
    gallery_path = base_dir / "models/cnn/experiments/sam_v2_face_crop/gallery_face_crops.png"
    plt.tight_layout()
    plt.savefig(str(gallery_path))
    print(f"GalerÃ­a generada en {gallery_path}")

if __name__ == "__main__":
    main()
