import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path
from PIL import Image

def main():
    base_dir = Path(__file__).resolve().parents[3]
    split_csv_path = base_dir / 'data' / 'metadata' / 'split.csv'
    out_dir = base_dir / 'results' / 'cnn' / 'logs'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(split_csv_path)
    
    # Seleccionar 4 imágenes por clase
    classes = df['class_id'].unique()
    samples = []
    for c in sorted(classes):
        c_df = df[df['class_id'] == c].head(4)
        for _, row in c_df.iterrows():
            samples.append(row)
            
    fig, axes = plt.subplots(len(classes), 4, figsize=(15, 12))
    
    for i, row in enumerate(samples):
        r = i // 4
        c = i % 4
        ax = axes[r, c]
        
        img_path = base_dir / 'data' / 'raw' / row['relative_path']
        if img_path.exists():
            img = Image.open(img_path)
            ax.imshow(img)
        
        ax.axis('off')
        ax.set_title(f"ID: {row['image_id']}\nClase: {row['class_name']} ({row['class_id']})\nSplit: {row['split']}", fontsize=8)
        
    plt.tight_layout()
    plt.savefig(out_dir / 'split_samples_with_labels.png')
    print("[OK] Generada grilla en results/cnn/logs/split_samples_with_labels.png")

if __name__ == "__main__":
    main()
