# ==============================================================================
# CELDA 1: FASE 1 - ANÁLISIS, CATALOGACIÓN Y DEDUPLICACIÓN (RUTAS MANUALES)
# ==============================================================================
import os
import hashlib
import json
import pandas as pd
import cv2
from pathlib import Path

# 1. Definición estricta de tus rutas locales de Windows
DATA_RAW_DIR = Path(r"C:\Users\Christian\Downloads\8266730")
PROJECT_DIR = Path(r"C:\Users\Christian\Proyecto_Prediccion")
DATA_METADATA_DIR = PROJECT_DIR / "data" / "metadata"

def calculate_sha256(file_path):
    """Calcula el hash SHA-256 de las imágenes para evitar duplicados."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def execute_dataset_analysis():
    # Asegurar existencia de la carpeta de metadatos en tu proyecto
    os.makedirs(DATA_METADATA_DIR, exist_ok=True)
    
    # Detectar clases excluyendo la carpeta 'Metadata'
    classes = sorted([
        d for d in os.listdir(DATA_RAW_DIR) 
        if os.path.isdir(DATA_RAW_DIR / d) and d not in ["Metadata", "metadata"]
    ])
    
    if not classes:
        print(f"Error: No se encontraron carpetas de clases dentro de: {DATA_RAW_DIR}")
        print("Verifica que hayas extraído las carpetas correctamente en esa ruta.")
        return
        
    class_mapping = {class_name: idx for idx, class_name in enumerate(classes)}
    
    # Guardar mapeo de clases
    with open(DATA_METADATA_DIR / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=4)
        
    records = []
    hashes_seen = set()
    duplicates_count = 0
    
    print("Iniciando escaneo y análisis de tus carpetas de rostros extraídas...")
    for class_name in classes:
        class_path = DATA_RAW_DIR / class_name
        for root, _, files in os.walk(class_path):
            for filename in files:
                if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                    
                img_path = Path(root) / filename
                
                # Control de duplicados por hash SHA-256
                img_hash = calculate_sha256(img_path)
                if img_hash in hashes_seen:
                    duplicates_count += 1
                    continue
                hashes_seen.add(img_hash)
                
                # Leer dimensiones
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                    
                h, w, c = img.shape
                records.append({
                    "image_id": img_hash[:16],
                    "filename": filename,
                    "clase": class_name,      # Nombre de columna 'clase' adaptado a tu código
                    "label": class_mapping[class_name],
                    "width": w,
                    "height": h,
                    "channels": c,
                    "aspect_ratio": round(w / h, 4),
                    "original_path": str(img_path)
                })

    # Generar DataFrame y guardar catálogo en la carpeta de tu proyecto
    df_catalog = pd.DataFrame(records)
    catalog_path = DATA_METADATA_DIR / "dataset_catalog.csv"
    df_catalog.to_csv(catalog_path, index=False)
    
    print("\n===============================")
    print("       RESUMEN DEL DATASET      ")
    print("===============================")
    print(f"Clases identificadas: {len(classes)} {classes}")
    print(f"Número de imágenes catalogadas: {len(df_catalog)}")
    print(f"Duplicados omitidos: {duplicates_count}")
    if len(df_catalog) > 0:
        print(f"Resolución mínima: {df_catalog['width'].min()}x{df_catalog['height'].min()}")
        print(f"Resolución máxima: {df_catalog['width'].max()}x{df_catalog['height'].max()}")
        print(f"Catálogo generado con éxito en: {catalog_path}")
    else:
        print("[ALERTA] No se encontraron imágenes. Verifica las rutas descompresionadas.")

execute_dataset_analysis()

# ==============================================================================
# CELDA 2: FASE 2 - MEJORAMIENTO Y PIPELINE DE PREPROCESAMIENTO (RUTAS MANUALES)
# ==============================================================================
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# Definición de rutas del proyecto
PROJECT_DIR = Path(r"C:\Users\Christian\Proyecto_Prediccion")
DATA_METADATA_DIR = PROJECT_DIR / "data" / "metadata"
DATA_PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

# Parámetros del preprocesamiento óptimos definidos directamente
TARGET_SIZE = 128
BILATERAL_CFG = {"d": 9, "sigma_color": 75, "sigma_space": 75}
CLAHE_CFG = {"clip_limit": 2.0, "tile_grid_size": (8, 8)}

def resize_with_padding(image, target_size, border_type=cv2.BORDER_REFLECT_101):
    """Redimensiona manteniendo aspecto y rellena con reflexión simétrica."""
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    
    padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right, border_type)
    return padded

def execute_preprocessing():
    catalog_path = DATA_METADATA_DIR / "dataset_catalog.csv"
    if not catalog_path.exists():
        raise FileNotFoundError(f"Debe ejecutar la Celda 1 de análisis primero. No existe: {catalog_path}")
        
    df_catalog = pd.read_csv(catalog_path)
    
    # Crear carpetas de destino de procesamiento dentro de tu proyecto
    os.makedirs(DATA_PROCESSED_DIR / "resized", exist_ok=True)
    os.makedirs(DATA_PROCESSED_DIR / "clahe", exist_ok=True)
    os.makedirs(DATA_PROCESSED_DIR / "binary", exist_ok=True)
    
    print(f"Preprocesando e implementando filtros en {len(df_catalog)} imágenes faciales...")
    for idx, row in df_catalog.iterrows():
        img_path = row["original_path"]
        img_id = row["image_id"]
        
        try:
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # 1. Escala de grises
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 2. Redimensionamiento con relleno reflectante
            resized = resize_with_padding(gray, TARGET_SIZE, cv2.BORDER_REFLECT_101)
            
            # 3. CLAHE
            clahe = cv2.createCLAHE(clipLimit=CLAHE_CFG["clip_limit"], tileGridSize=CLAHE_CFG["tile_grid_size"])
            img_clahe = clahe.apply(resized)
            
            # 4. Filtro Bilateral sobre la imagen CLAHE
            img_denoised = cv2.bilateralFilter(img_clahe, d=BILATERAL_CFG["d"], sigmaColor=BILATERAL_CFG["sigma_color"], sigmaSpace=BILATERAL_CFG["sigma_space"])
            
            # 5. Binarización de Otsu
            _, img_binary = cv2.threshold(img_denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Guardar salidas ordenadamente en tu carpeta del proyecto usando el ID de hash
            cv2.imwrite(str(DATA_PROCESSED_DIR / "resized" / f"{img_id}_resized.png"), resized)
            cv2.imwrite(str(DATA_PROCESSED_DIR / "clahe" / f"{img_id}_clahe.png"), img_denoised)
            cv2.imwrite(str(DATA_PROCESSED_DIR / "binary" / f"{img_id}_binary.png"), img_binary)
            
        except Exception as e:
            print(f"Fallo en procesamiento de la imagen {img_id}: {e}")
            continue

    print("Pipeline de mejoramiento y preprocesamiento ejecutado con éxito en tu directorio de proyecto.")

execute_preprocessing()

# ==============================================================================
# CELDA 3: FASE 3 - EXTRACCIÓN DE CARACTERÍSTICAS (HU, HOG, SPATIAL LBP)
# ==============================================================================
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.feature import hog, local_binary_pattern

# 1. Rutas locales de tu proyecto
PROJECT_DIR = Path(r"C:\Users\Christian\Proyecto_Prediccion")
DATA_METADATA_DIR = PROJECT_DIR / "data" / "metadata"
DATA_PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
DATA_FEATURES_DIR = PROJECT_DIR / "data" / "features"

# Parámetros fijos de descriptores para Keras/Scikit-Image
HOG_CFG = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2)}
LBP_CFG = {"radius": 1, "neighbors": 8, "grid_size": (4, 4)} # LBP espacial de 4x4 celdas

def extract_hu_features(binary_img):
    """Calcula los 7 Momentos de Hu invariantes con escalamiento logarítmico."""
    momentos = cv2.moments(binary_img)
    hu_moments = cv2.HuMoments(momentos).flatten()
    # Transformación logarítmica para estabilizar valores numéricos decimales
    hu_log = []
    for val in hu_moments:
        if val != 0:
            hu_log.append(-1.0 * np.sign(val) * np.log10(np.abs(val)))
        else:
            hu_log.append(0.0)
    return np.array(hu_log)

def extract_hog_features(clahe_img):
    """Extrae características HOG sobre la imagen contrastada."""
    features = hog(
        clahe_img,
        orientations=HOG_CFG["orientations"],
        pixels_per_cell=HOG_CFG["pixels_per_cell"],
        cells_per_block=HOG_CFG["cells_per_block"],
        visualize=False
    )
    return features

def extract_spatial_lbp_features(clahe_img):
    """Extrae LBP aplicando Histograma Espacial (4x4) para preservar rasgos geométricos."""
    grid_h, grid_w = LBP_CFG["grid_size"]
    R = LBP_CFG["radius"]
    P = LBP_CFG["neighbors"]
    
    # LBP uniforme global
    lbp_full = local_binary_pattern(clahe_img, P, R, method="uniform")
    
    img_h, img_w = clahe_img.shape
    cell_h = img_h // grid_h
    cell_w = img_w // grid_w
    
    spatial_histograms = []
    
    # Procesar sub-región por sub-región
    for r in range(grid_h):
        for c in range(grid_w):
            cell = lbp_full[r*cell_h : (r+1)*cell_h, c*cell_w : (c+1)*cell_w]
            # Patrón uniforme genera P+2 bins de histograma
            hist, _ = np.histogram(cell, bins=np.arange(0, P + 3), range=(0, P + 2))
            
            # Normalizar para robustez ante variaciones de luz local
            hist = hist.astype("float32")
            hist /= (hist.sum() + 1e-6)
            spatial_histograms.append(hist)
            
    return np.concatenate(spatial_histograms)

def execute_feature_extraction():
    os.makedirs(DATA_FEATURES_DIR, exist_ok=True)
    
    catalog_path = DATA_METADATA_DIR / "dataset_catalog.csv"
    if not catalog_path.exists():
        raise FileNotFoundError(f"No se encontró el catálogo de imágenes en: {catalog_path}")
        
    df_catalog = pd.read_csv(catalog_path)
    total_imgs = len(df_catalog)
    
    hu_data, hog_data, lbp_data = [], [], []
    
    print(f"Iniciando extracción de características de {total_imgs} imágenes preprocesadas...")
    print("---------------------------------------------------------------------------")
    
    t_start = time.perf_counter()
    
    for idx, row in df_catalog.iterrows():
        img_id = row["image_id"]
        clase = row["clase"]  # Mantiene consistencia con el nombre 'clase'
        label = row["label"]
        
        # Rutas de las imágenes procesadas en la Fase 2
        path_binary = DATA_PROCESSED_DIR / "binary" / f"{img_id}_binary.png"
        path_clahe = DATA_PROCESSED_DIR / "clahe" / f"{img_id}_clahe.png"
        
        # Importar OpenCV dentro del bucle si no está cargado globalmente
        import cv2
        img_binary = cv2.imread(str(path_binary), cv2.IMREAD_GRAYSCALE)
        img_clahe = cv2.imread(str(path_clahe), cv2.IMREAD_GRAYSCALE)
        
        if img_binary is None or img_clahe is None:
            continue
            
        # 1. Extracción de Momentos de Hu
        t0 = time.perf_counter()
        hu_vec = extract_hu_features(img_binary)
        t_hu = (time.perf_counter() - t0) * 1000  # Convertir a milisegundos
        
        hu_row = {"image_id": img_id, "clase": clase, "label": label, "time_ms": t_hu}
        for i, val in enumerate(hu_vec):
            hu_row[f"hu_{i}"] = val
        hu_data.append(hu_row)
        
        # 2. Extracción de HOG
        t0 = time.perf_counter()
        hog_vec = extract_hog_features(img_clahe)
        t_hog = (time.perf_counter() - t0) * 1000
        
        hog_row = {"image_id": img_id, "clase": clase, "label": label, "time_ms": t_hog}
        for i, val in enumerate(hog_vec):
            hog_row[f"hog_{i}"] = val
        hog_data.append(hog_row)
        
        # 3. Extracción de LBP Espacial 4x4
        t0 = time.perf_counter()
        lbp_vec = extract_spatial_lbp_features(img_clahe)
        t_lbp = (time.perf_counter() - t0) * 1000
        
        lbp_row = {"image_id": img_id, "clase": clase, "label": label, "time_ms": t_lbp}
        for i, val in enumerate(lbp_vec):
            lbp_row[f"lbp_{i}"] = val
        lbp_data.append(lbp_row)
        
        # Imprimir progreso cada 50 imágenes para monitoreo en vivo
        if (idx + 1) % 50 == 0 or (idx + 1) == total_imgs:
            print(f"[PROGRESO] Procesadas {idx + 1}/{total_imgs} imágenes... (Último ID: {img_id})")

    # Guardar conjuntos de datos como archivos CSV listos para Aprendizaje Automático
    df_hu = pd.DataFrame(hu_data)
    df_hog = pd.DataFrame(hog_data)
    df_lbp = pd.DataFrame(lbp_data)
    
    df_hu.to_csv(DATA_FEATURES_DIR / "features_hu.csv", index=False)
    df_hog.to_csv(DATA_FEATURES_DIR / "features_hog.csv", index=False)
    df_lbp.to_csv(DATA_FEATURES_DIR / "features_lbp.csv", index=False)
    
    total_time = time.perf_counter() - t_start
    print("---------------------------------------------------------------------------")
    print(f"¡PROCESO COMPLETADO en {total_time:.2f} segundos!")
    print(f"-> Hu Moments CSV exportado en: {DATA_FEATURES_DIR / 'features_hu.csv'}")
    print(f"-> HOG CSV exportado en: {DATA_FEATURES_DIR / 'features_hog.csv'}")
    print(f"-> LBP Espacial CSV exportado en: {DATA_FEATURES_DIR / 'features_lbp.csv'}")

execute_feature_extraction()



