import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Ensure src is in path
src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.append(src_dir)

from vision.feature_extraction.preprocessing import apply_preprocessing_pipeline
from vision.feature_extraction.hog_extractor import extract_hog
from vision.feature_extraction.lbp_extractor import extract_spatial_lbp

def main():
    base_dir = Path.cwd()
    data_metadata = base_dir / "data" / "metadata" / "split.csv"
    hog_csv_path = base_dir / "data" / "features" / "features_hog.csv"
    lbp_csv_path = base_dir / "data" / "features" / "features_lbp.csv"
    
    split_df = pd.read_csv(data_metadata)
    hog_df = pd.read_csv(hog_csv_path).set_index("image_id")
    lbp_df = pd.read_csv(lbp_csv_path).set_index("image_id")
    
    # Filter Train and Validation
    target_df = split_df[split_df["split"].isin(["train", "validation"])]
    total = len(target_df)
    
    print(f"Validando extractores en {total} imágenes (Train + Validation)...")
    
    hog_failures = []
    lbp_failures = []
    
    for i, (_, row) in enumerate(target_df.iterrows(), 1):
        img_id = row["image_id"]
        original_path = base_dir / "data" / "raw" / row["relative_path"]
        
        if not original_path.exists():
            print(f"ERROR: No se encuentra {original_path}")
            continue
            
        import cv2
        raw_img = cv2.imread(str(original_path))
        if raw_img is None:
            print(f"ERROR: No se pudo leer {original_path}")
            continue
            
        preprocessed = apply_preprocessing_pipeline(raw_img)
        
        # HOG
        my_hog = extract_hog(preprocessed)
        orig_hog = hog_df.loc[img_id].values[3:].astype(np.float64)
        hog_mae = np.mean(np.abs(my_hog - orig_hog))
        if hog_mae > 1e-4:
            hog_failures.append(img_id)
            
        # LBP
        my_lbp = extract_spatial_lbp(preprocessed)
        orig_lbp = lbp_df.loc[img_id].values[3:].astype(np.float64)
        lbp_mae = np.mean(np.abs(my_lbp - orig_lbp))
        if lbp_mae > 1e-4:
            lbp_failures.append(img_id)
            
        if i % 50 == 0:
            print(f"Procesado {i}/{total}...")
            
    print("\n--- RESULTADOS FINALES DE VALIDACIÓN ---")
    print(f"Imágenes comparadas: {total}")
    print(f"HOG: {total - len(hog_failures)}/{total} cumplen tolerancia 1e-4.")
    if hog_failures:
        print(f"Fallas HOG: {len(hog_failures)}")
    print(f"LBP: {total - len(lbp_failures)}/{total} cumplen tolerancia 1e-4.")
    if lbp_failures:
        print(f"Fallas LBP: {len(lbp_failures)}")

if __name__ == "__main__":
    main()
