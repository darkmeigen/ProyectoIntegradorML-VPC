import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import hashlib
import uuid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def get_file_hash(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()

def augment_image(image, seed):
    np.random.seed(seed)
    h, w = image.shape[:2]
    
    # Force at least some noticeable transformation
    angle = np.random.choice([np.random.uniform(-10, -3), np.random.uniform(3, 10)])
    scale = np.random.choice([np.random.uniform(0.95, 0.98), np.random.uniform(1.02, 1.05)])
    tx = np.random.choice([np.random.uniform(-0.05, -0.02), np.random.uniform(0.02, 0.05)]) * w
    ty = np.random.choice([np.random.uniform(-0.05, -0.02), np.random.uniform(0.02, 0.05)]) * h
    
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    
    transformed = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    
    flip = False
    if np.random.rand() > 0.5:
        transformed = cv2.flip(transformed, 1)
        flip = True
        
    gamma = 1.0
    if np.random.rand() > 0.3:
        gamma = np.random.uniform(0.8, 1.2)
        transformed = (transformed / 255.0) ** gamma * 255.0
        transformed = np.clip(transformed, 0, 255).astype(np.uint8)
        
    noise_applied = False
    if np.random.rand() > 0.7:
        noise = np.random.normal(0, 3, transformed.shape).astype(np.float32)
        transformed = cv2.add(transformed.astype(np.float32), noise)
        transformed = np.clip(transformed, 0, 255).astype(np.uint8)
        noise_applied = True
        
    params = {
        "rotation": float(angle),
        "translation_x": float(tx/w),
        "translation_y": float(ty/h),
        "zoom": float(scale),
        "flip_horizontal": flip,
        "gamma": float(gamma),
        "noise": noise_applied
    }
    
    return transformed, params

def main():
    base_dir = Path.cwd()
    split_df = pd.read_csv(base_dir / "data" / "metadata" / "split.csv")
    train_df = split_df[split_df["split"] == "train"]
    
    minority_classes = ["Afro-ecuadorians", "European descendants", "Indigenous"]
    majority_df = train_df[train_df["class_name"] == "Mestizos"]
    
    seeds = [42, 52, 62]
    
    for s in seeds:
        print(f"\n--- GENERANDO OVERSAMPLING SEED {s} ---")
        np.random.seed(s)
        
        out_dir = base_dir / "data" / "experiments" / "balancing" / "oversampling" / f"seed_{s}"
        img_dir = out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        
        manifest_rows = []
        
        # We need to collect some examples for the visual grid
        examples = {cls: [] for cls in minority_classes}
        
        for cls in minority_classes:
            cls_df = train_df[train_df["class_name"] == cls]
            original_imgs = cls_df.to_dict("records")
            
            # Distribute 161 items among 35 originals evenly
            choices = original_imgs * 4 + list(np.random.choice(original_imgs, 21, replace=False))
            
            for i, row in enumerate(choices):
                orig_path = base_dir / "data" / "raw" / row["relative_path"]
                img = cv2.imread(str(orig_path))
                if img is None:
                    print(f"Error reading {orig_path}")
                    continue
                
                # Synthetic generation seed must be unique per item to avoid duplicates
                item_seed = s + hash(row["image_id"]) % 10000 + i
                synthetic_img, params = augment_image(img, item_seed)
                
                syn_id = uuid.uuid4().hex[:16]
                syn_filename = f"{syn_id}.jpg"
                syn_path = img_dir / syn_filename
                cv2.imwrite(str(syn_path), synthetic_img)
                
                if (i+1) % 50 == 0:
                    print(f"[{cls}] Generados {i+1}/161", flush=True)
                
                file_hash = get_file_hash(syn_path)
                
                manifest_rows.append({
                    "image_id": syn_id,
                    "parent_image_id": row["image_id"],
                    "class_id": row["class_id"],
                    "class_name": row["class_name"],
                    "split_original": "train",
                    "balancing_scenario": "oversampling",
                    "seed": s,
                    "rotation": params["rotation"],
                    "translation_x": params["translation_x"],
                    "translation_y": params["translation_y"],
                    "zoom": params["zoom"],
                    "flip_horizontal": params["flip_horizontal"],
                    "gamma": params["gamma"],
                    "noise": params["noise"],
                    "relative_path": f"experiments/balancing/oversampling/seed_{s}/images/{syn_filename}",
                    "file_hash": file_hash,
                    "is_synthetic": True
                })
                
                if len(examples[cls]) < 3:
                    # Save a pair of (original, synthetic)
                    examples[cls].append((img, synthetic_img))
        
        # Add originals to manifest (for this seed's complete dataset)
        for _, row in train_df.iterrows():
            orig_path = base_dir / "data" / "raw" / row["relative_path"]
            file_hash = get_file_hash(orig_path)
            
            manifest_rows.append({
                "image_id": row["image_id"],
                "parent_image_id": row["image_id"],
                "class_id": row["class_id"],
                "class_name": row["class_name"],
                "split_original": "train",
                "balancing_scenario": "oversampling",
                "seed": s,
                "rotation": 0.0,
                "translation_x": 0.0,
                "translation_y": 0.0,
                "zoom": 1.0,
                "flip_horizontal": False,
                "gamma": 1.0,
                "noise": False,
                "relative_path": row["relative_path"],
                "file_hash": file_hash,
                "is_synthetic": False
            })
            
        manifest_df = pd.DataFrame(manifest_rows)
        manifest_path = out_dir / f"augmentation_manifest_seed_{s}.csv"
        manifest_df.to_csv(manifest_path, index=False)
        
        # Validations
        assert len(manifest_df) == 784, f"Esperados 784, obtenidos {len(manifest_df)}"
        assert manifest_df["class_name"].value_counts().eq(196).all(), "Las clases no están balanceadas a 196"
        assert manifest_df["is_synthetic"].sum() == 483, "Faltan sintéticos"
        assert not manifest_df["file_hash"].duplicated().any(), "Hay imágenes duplicadas físicamente (hash collision)!"
        
        print(f"Seed {s} completada y verificada: 784 registros, 483 sintéticos únicos.")
        
        # Create visual grid
        fig, axes = plt.subplots(3, 6, figsize=(15, 8))
        fig.suptitle(f"Ejemplos de Aumentación (Seed {s})", fontsize=16)
        
        for i, cls in enumerate(minority_classes):
            for j in range(3):
                orig_img, syn_img = examples[cls][j]
                
                ax_orig = axes[i, j*2]
                ax_orig.imshow(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
                ax_orig.set_title(f"Orig: {cls}")
                ax_orig.axis("off")
                
                ax_syn = axes[i, j*2 + 1]
                ax_syn.imshow(cv2.cvtColor(syn_img, cv2.COLOR_BGR2RGB))
                ax_syn.set_title("Sintético")
                ax_syn.axis("off")
                
        plt.tight_layout()
        plt.savefig(base_dir / "results" / "experiments" / "balancing" / f"augmentation_examples_seed_{s}.png")
        plt.close()

if __name__ == "__main__":
    main()
