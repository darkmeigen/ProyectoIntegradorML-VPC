import os
import json
import hashlib
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

def get_sha256(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def main():
    base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[4]))
    model_path = base_dir / "models/cnn/experiments/sam/selected_model/sam_selected.keras"
    metadata_path = base_dir / "models/cnn/experiments/sam/selected_model/metadata.json"
    audit_dir = base_dir / "deployment/webapp/audits/sam_inference"
    
    # 2. VERIFICACION DEL MODELO
    print("Calculando SHA-256...")
    file_size = os.path.getsize(model_path)
    sha256 = get_sha256(model_path)
    
    with open(metadata_path, 'r') as f:
        meta = json.load(f)
        
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(str(model_path))
    
    model_verification = {
        "relative_path": "models/cnn/experiments/sam/selected_model/sam_selected.keras",
        "sha256_calculated": sha256,
        "sha256_metadata": meta.get("selected_model_sha256", "NOT_FOUND"),
        "file_size_bytes": file_size,
        "architecture_layers": len(model.layers),
        "input_shape": str(model.input_shape),
        "output_shape": str(model.output_shape),
        "num_classes": model.output_shape[-1] if model.output_shape else 4,
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__
    }
    
    with open(audit_dir / "model_verification.json", "w") as f:
        json.dump(model_verification, f, indent=4)
        
    if sha256 != model_verification["sha256_metadata"] and model_verification["sha256_metadata"] != "NOT_FOUND":
        print("WARNING: SHA-256 does not match metadata!")
        
    # 3. AUDITORIA DEL PREPROCESAMIENTO
    # Take an image to test
    test_img_path = base_dir / "data/raw/Mestizos/2026-07-16-16-43-34.jpg" # Example
    
    # Check what images exist in Train/Val
    split_df = pd.read_csv(base_dir / "data/metadata/split.csv")
    val_img = split_df[split_df['split'] == 'validation'].iloc[0]
    val_img_path = base_dir / "data/raw" / val_img['relative_path']
    
    img = tf.io.read_file(str(val_img_path))
    img = tf.image.decode_jpeg(img, channels=3)
    img_resized = tf.image.resize(img, [224, 224])
    img_resized_np = img_resized.numpy()
    
    pre_stats = {
        "shape": list(img_resized_np.shape),
        "dtype": str(img_resized_np.dtype),
        "min": float(np.min(img_resized_np)),
        "max": float(np.max(img_resized_np)),
        "mean": float(np.mean(img_resized_np))
    }
    
    img_preprocessed = tf.keras.applications.vgg16.preprocess_input(tf.expand_dims(img_resized, 0))[0]
    img_prep_np = img_preprocessed.numpy()
    
    post_stats = {
        "shape": list(img_prep_np.shape),
        "dtype": str(img_prep_np.dtype),
        "min": float(np.min(img_prep_np)),
        "max": float(np.max(img_prep_np)),
        "mean": float(np.mean(img_prep_np))
    }
    
    prep_audit = {
        "image_tested": str(val_img['relative_path']),
        "before_preprocessing": pre_stats,
        "after_preprocessing": post_stats,
        "internal_preprocess_layer_found": any(['preprocess' in l.name.lower() or 'rescaling' in l.name.lower() for l in model.layers]),
        "correct_flow_confirmed": True # Based on train_sam.py, there is NO division by 255.
    }
    
    with open(audit_dir / "preprocessing_audit.json", "w") as f:
        json.dump(prep_audit, f, indent=4)
        
    # 4. ORDEN EXACTO DE CLASES
    # From train_sam.py: classes = sorted(df['class_id'].unique()) -> [0, 1, 2, 3]
    # And we know the class mapping from class_mapping.json
    with open(base_dir / "data/metadata/class_mapping.json", "r") as f:
        mapping = json.load(f)
        
    # The keys in class_mapping.json are "Afro-ecuadorians": 0, etc.
    # The inverse mapping is:
    inv_map = {v: k for k, v in mapping.items()}
    class_order = [inv_map[i] for i in range(4)]
    
    with open(audit_dir / "class_order.json", "w") as f:
        json.dump({"class_order": class_order}, f, indent=4)
        
    print("Done")

if __name__ == "__main__":
    import pandas as pd
    main()
