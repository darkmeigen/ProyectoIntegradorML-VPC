import sys
from pathlib import Path

def capture_summary(model, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
        
import matplotlib.pyplot as plt
import numpy as np

def generate_augmentation_gallery(train_generator, output_dir, num_samples=5):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Take one batch
    images, labels = next(train_generator)
    
    plt.figure(figsize=(15, 10))
    for i in range(min(num_samples, len(images))):
        plt.subplot(1, num_samples, i+1)
        # Inverse transform preprocess_input (from [-1, 1] to [0, 1])
        img = (images[i] + 1.0) / 2.0
        # Clip just in case
        img = np.clip(img, 0, 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Class: {int(labels[i])}")
        
    gallery_path = output_dir / "augmentation_sample.png"
    plt.tight_layout()
    plt.savefig(gallery_path)
    plt.close()
    print(f"Galería de aumentación generada en {gallery_path}")

if __name__ == "__main__":
    from src.machine.cnn.mobilenetv2_friend.model_builder import build_mobilenetv2_friend
    from src.machine.cnn.mobilenetv2_friend.config import RESULTS_DIR
    from src.machine.cnn.mobilenetv2_friend.data_loader import get_data_loaders
    
    # Model architecture
    model = build_mobilenetv2_friend()
    txt_path = RESULTS_DIR / "model_architecture.txt"
    json_path = RESULTS_DIR / "model_architecture.json"
    
    capture_summary(model, txt_path)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        f.write(model.to_json())
        
    print(f"Archivos de resumen guardados en {txt_path} y {json_path}")
    
    # Augmentation gallery
    train_gen, _, _ = get_data_loaders()
    gallery_dir = RESULTS_DIR / "audits" / "augmentation_gallery"
    generate_augmentation_gallery(train_gen, gallery_dir)
