import os
import json
import hashlib
from pathlib import Path

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    script_path = base_dir / "src/machine/cnn/sam_v2_face_crop/preprocess_dataset.py"
    manifest_path = base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv"
    
    def compute_sha256(filepath):
        if not filepath.exists():
            return None
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
        
    config = {
        "detector": "MTCNN",
        "detector_version": "1.0.0",
        "margin": 0.20,
        "strategy": "square",
        "padding": "REFLECT",
        "padding_fallback": "REPLICATE / SYMMETRIC",
        "resize_method": "tf.image.resize (bilinear)",
        "resize_size": [224, 224],
        "resize_antialias": False,
        "color_conversion": "RGB",
        "preprocessing": "tf.keras.applications.vgg16.preprocess_input",
        "valid_images": 362,
        "rejected_images": 3,
        "manifest_sha256": compute_sha256(manifest_path),
        "script_sha256": compute_sha256(script_path)
    }
    
    config_path = out_dir / "crop_pipeline_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
        
    print(f"Pipeline de recorte congelado y documentado en: {config_path}")

if __name__ == "__main__":
    main()
