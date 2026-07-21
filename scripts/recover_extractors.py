import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from pathlib import Path
import json

base_dir = Path.cwd()
data_metadata = base_dir / "data" / "metadata" / "split.csv"
hog_csv_path = base_dir / "data" / "features" / "features_hog.csv"
lbp_csv_path = base_dir / "data" / "features" / "features_lbp.csv"
out_dir = base_dir / "results" / "experiments" / "balancing" / "extractor_recovery"
out_dir.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = 128

def resize_with_padding(image, target_size, border_type=cv2.BORDER_REFLECT_101):
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    return cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right, border_type)

def preprocessing_pipeline(img_path):
    # Read color then gray, or read grayscale directly. In original, it was probably color to gray
    img = cv2.imread(str(img_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    resized = resize_with_padding(gray, TARGET_SIZE, cv2.BORDER_REFLECT_101)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(resized)
    
    img_denoised = cv2.bilateralFilter(img_clahe, d=9, sigmaColor=75, sigmaSpace=75)
    
    # We must mimic saving to disk and loading, as OpenCV imwrite rounds to uint8 0-255.
    _, encoded = cv2.imencode('.png', img_denoised)
    reloaded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return reloaded

def extract_hog(img):
    return hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=False)

def extract_spatial_lbp(img):
    grid_h, grid_w = 4, 4
    R, P = 1, 8
    lbp_full = local_binary_pattern(img, P, R, method="uniform")
    img_h, img_w = img.shape
    cell_h = img_h // grid_h
    cell_w = img_w // grid_w
    spatial_histograms = []
    
    # Original spatial logic: 4x4 loops
    for i in range(grid_h):
        for j in range(grid_w):
            cell = lbp_full[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
            hist, _ = np.histogram(cell.ravel(), bins=10, range=(0, 10))
            hist = hist.astype(np.float32)
            hist /= (hist.sum() + 1e-7)
            spatial_histograms.extend(hist.tolist())
    return np.array(spatial_histograms)

def main():
    split_df = pd.read_csv(data_metadata)
    hog_df = pd.read_csv(hog_csv_path).set_index("image_id")
    lbp_df = pd.read_csv(lbp_csv_path).set_index("image_id")
    
    # Pick 20 images randomly
    sample_df = split_df.sample(20, random_state=42)
    
    hog_results = []
    lbp_results = []
    
    match_hog_count = 0
    match_lbp_count = 0
    
    for _, row in sample_df.iterrows():
        img_id = row["image_id"]
        # Raw images are supposed to be in 'data/raw/...' but let's check split paths
        # Wait, the split.csv contains original paths or we have to construct it
        original_path = base_dir / "data" / "raw" / row["relative_path"]
        if not original_path.exists():
             print(f"Skipping {img_id}, not found")
             continue
             
        preprocessed = preprocessing_pipeline(original_path)
        
        # HOG
        my_hog = extract_hog(preprocessed)
        orig_hog = hog_df.loc[img_id].values[3:] # Skip class, label, time_ms
        orig_hog = orig_hog.astype(np.float64)
        
        hog_mae = np.mean(np.abs(my_hog - orig_hog))
        hog_max_err = np.max(np.abs(my_hog - orig_hog))
        hog_corr = np.corrcoef(my_hog, orig_hog)[0, 1]
        is_hog_match = hog_mae < 1e-4
        match_hog_count += int(is_hog_match)
        
        hog_results.append({
            "image_id": img_id,
            "dim_original": len(orig_hog),
            "dim_candidate": len(my_hog),
            "mae": hog_mae,
            "max_err": hog_max_err,
            "correlation": hog_corr,
            "match": is_hog_match
        })
        
        # LBP
        my_lbp = extract_spatial_lbp(preprocessed)
        orig_lbp = lbp_df.loc[img_id].values[3:]
        orig_lbp = orig_lbp.astype(np.float64)
        
        lbp_mae = np.mean(np.abs(my_lbp - orig_lbp))
        lbp_max_err = np.max(np.abs(my_lbp - orig_lbp))
        lbp_corr = np.corrcoef(my_lbp, orig_lbp)[0, 1] if np.std(my_lbp) > 0 else 0
        is_lbp_match = lbp_mae < 1e-4
        match_lbp_count += int(is_lbp_match)
        
        lbp_results.append({
            "image_id": img_id,
            "dim_original": len(orig_lbp),
            "dim_candidate": len(my_lbp),
            "mae": lbp_mae,
            "max_err": lbp_max_err,
            "correlation": lbp_corr,
            "match": is_lbp_match
        })
        
    pd.DataFrame(hog_results).to_csv(out_dir / "hog_candidate_comparison.csv", index=False)
    pd.DataFrame(lbp_results).to_csv(out_dir / "lbp_candidate_comparison.csv", index=False)
    
    report = {
        "tested_images": len(sample_df),
        "hog": {
            "recovered": match_hog_count == len(sample_df),
            "match_rate": match_hog_count / len(sample_df),
            "parameters_used": "CLAHE + BilateralFilter, HOG(orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2))"
        },
        "lbp": {
            "recovered": match_lbp_count == len(sample_df),
            "match_rate": match_lbp_count / len(sample_df),
            "parameters_used": "CLAHE + BilateralFilter, LBP(R=1, P=8, uniform, grid=4x4)"
        }
    }
    
    with open(out_dir / "extractor_recovery_report.json", "w") as f:
        json.dump(report, f, indent=4)
        
    md_content = f"""# Forensic Recovery Report

## Objetivo
Reproducir exactamente las características de `features_hog.csv` y `features_lbp.csv` que fueron encontradas en el sistema, pero cuyo código de extracción había sido borrado.

## Metodología
Buscando en los logs y objetos borrados de Git (commit `5f7488d3`), recuperamos el archivo `Vision.ipynb`. Replicamos el pipeline de preprocesamiento (CLAHE -> Bilateral Filter -> imwrite -> imread) y los extractores.

## Resultados
Se analizaron {len(sample_df)} imágenes aleatorias:
- **HOG Recuperado**: {'Sí' if report['hog']['recovered'] else 'No'} ({match_hog_count}/{len(sample_df)} coincidencias perfectas, MAE < 1e-4)
- **LBP Recuperado**: {'Sí' if report['lbp']['recovered'] else 'No'} ({match_lbp_count}/{len(sample_df)} coincidencias perfectas, MAE < 1e-4)

## Conclusión
{"Podemos proceder con el Escenario B de Oversampling físico porque los extractores están 100% recuperados y podemos generar las características de las imágenes aumentadas." if report['hog']['recovered'] and report['lbp']['recovered'] else "FALLO en la recuperación forense. No podemos generar imágenes sintéticas."}
"""
    with open(out_dir / "extractor_recovery_report.md", "w", encoding="utf-8") as f:
        f.write(md_content)

if __name__ == "__main__":
    main()
