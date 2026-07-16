import os
import cv2
import hashlib
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import platform
import psutil
from collections import defaultdict
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.shared.paths import get_path, get_project_root
from src.shared.config_loader import get_config

def calculate_sha256(filepath):
    sha256_hash = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    except Exception:
        return None

def analyze_dataset():
    config = get_config()
    raw_dir = get_path(config['paths']['data_raw'])
    supported_exts = set(config['vision']['dataset']['supported_extensions'])
    
    # Asegurar que el directorio base exista
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Obtener clases de los subdirectorios directamente en raw_dir y ordenarlas
    classes = sorted([d.name for d in raw_dir.iterdir() if d.is_dir()])
    
    # Validar que existan clases
    if not classes:
        raise ValueError(f"No se encontraron directorios de clases en {raw_dir}. Asegúrese de extraer los datos.")
        
    class_mapping = {cls_name: idx for idx, cls_name in enumerate(classes)}
    
    # Guardar mapping
    mapping_path = get_path(config['paths']['data_metadata']) / "class_mapping.json"
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=4)
        
    records = []
    non_image_files = []
    corrupted_files = []
    
    global_counter = 0
    total_files_scanned = 0
    
    for cls_name in classes:
        cls_dir = raw_dir / cls_name
        # Rglob para buscar recursivamente
        files = sorted([f for f in cls_dir.rglob("*") if f.is_file()])
        
        for f in files:
            total_files_scanned += 1
            ext = f.suffix.lower()
            if ext not in supported_exts:
                non_image_files.append({"filepath": str(f), "extension": ext})
                continue
                
            file_size = f.stat().st_size
            sha256 = calculate_sha256(f)
            
            # Deterministic ID independent of SHA256
            image_id = f"{class_mapping[cls_name]:02d}_{global_counter:06d}"
            global_counter += 1
            
            # Intentar leer la imagen
            img = cv2.imread(str(f))
            if img is None:
                corrupted_files.append({"filepath": str(f), "error": "cv2.imread devolvió None"})
                records.append({
                    "image_id": image_id,
                    "filename": f.name,
                    "relative_path": f.relative_to(get_project_root()).as_posix(),
                    "class_name": cls_name,
                    "class_id": class_mapping[cls_name],
                    "width": pd.NA,
                    "height": pd.NA,
                    "channels": pd.NA,
                    "format": ext,
                    "file_size_bytes": file_size,
                    "sha256": sha256,
                    "valid": False,
                    "validation_message": "Corrupt or unreadable image"
                })
                continue
            
            h, w, c = img.shape if len(img.shape) == 3 else (img.shape[0], img.shape[1], 1)
            
            records.append({
                "image_id": image_id,
                "filename": f.name,
                "relative_path": f.relative_to(get_project_root()).as_posix(),
                "class_name": cls_name,
                "class_id": class_mapping[cls_name],
                "width": w,
                "height": h,
                "channels": c,
                "format": ext,
                "file_size_bytes": file_size,
                "sha256": sha256,
                "valid": True,
                "validation_message": "OK"
            })
            
    df_catalog = pd.DataFrame(records)
    
    # Check if there are valid images
    valid_count = len(df_catalog[df_catalog['valid'] == True]) if not df_catalog.empty else 0
    if valid_count == 0:
        raise ValueError(f"No se detectaron imágenes válidas tras escanear {total_files_scanned} archivos en las clases: {classes}.")

    # Detección de duplicados (basado solo en sha256)
    duplicates = []
    if not df_catalog.empty:
        sha_counts = df_catalog['sha256'].value_counts()
        dup_shas = sha_counts[sha_counts > 1].index
        dup_records = df_catalog[df_catalog['sha256'].isin(dup_shas)]
        if 'relative_path' in dup_records.columns:
            duplicates = dup_records[['image_id', 'relative_path', 'sha256']].to_dict('records')
    
    # Guardar catálogo
    catalog_path = get_path(config['paths']['data_metadata']) / "dataset_catalog.csv"
    df_catalog.to_csv(catalog_path, index=False)
    
    # Análisis estadístico
    stats_dir = get_path(config['paths']['results_vision']) / "dataset_analysis"
    stats_dir.mkdir(parents=True, exist_ok=True)
    
    valid_df = df_catalog[df_catalog['valid'] == True]
    
    # 1. Class distribution
    class_dist = valid_df['class_name'].value_counts().reset_index()
    class_dist.columns = ['class_name', 'count']
    class_dist['percentage'] = (class_dist['count'] / len(valid_df) * 100).round(2)
    class_dist.to_csv(stats_dir / "class_distribution.csv", index=False)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(class_dist['class_name'], class_dist['count'], color='skyblue')
    plt.title('Distribución de Clases (Imágenes Válidas)')
    plt.xlabel('Clase')
    plt.ylabel('Cantidad de Imágenes')
    plt.xticks(rotation=45)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval, int(yval), va='bottom', ha='center')
    plt.tight_layout()
    plt.savefig(stats_dir / "class_distribution.png", dpi=config['reporting']['visuals']['dpi'])
    plt.close()
    
    # 2. Dimensions
    dims = valid_df[['width', 'height']].copy()
    dims.to_csv(stats_dir / "image_dimensions.csv", index=False)
    
    # 3. Guardar reportes de problemas
    pd.DataFrame(corrupted_files).to_csv(stats_dir / "corrupted_images.csv", index=False)
    pd.DataFrame(non_image_files).to_csv(stats_dir / "non_image_files.csv", index=False)
    pd.DataFrame(duplicates).to_csv(stats_dir / "duplicate_images.csv", index=False)
    
    # 4. Generar grilla de ejemplos
    grid_rows, grid_cols = config['reporting']['visuals']['sample_grid_size']
    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=(15, 15))
    axes = axes.flatten()
    
    # Tomar muestras aleatorias por clase
    sampled_images = []
    for cls_name in classes:
        cls_imgs = valid_df[valid_df['class_name'] == cls_name]
        n_samples_per_class = max(1, (grid_rows * grid_cols) // max(1, len(classes)))
        if not cls_imgs.empty:
            samples = cls_imgs.sample(n=min(len(cls_imgs), n_samples_per_class), random_state=config['project']['global_seed'])
            sampled_images.extend(samples.to_dict('records'))
            
    # Rellenar hasta grid_rows * grid_cols si faltan, usando aleatorias
    remaining = (grid_rows * grid_cols) - len(sampled_images)
    if remaining > 0 and len(valid_df) > len(sampled_images):
        # Obtener los IDs ya seleccionados
        sampled_ids = [s['image_id'] for s in sampled_images]
        avail = valid_df[~valid_df['image_id'].isin(sampled_ids)]
        if not avail.empty:
            extra = avail.sample(n=min(len(avail), remaining), random_state=config['project']['global_seed'])
            sampled_images.extend(extra.to_dict('records'))
            
    for i, ax in enumerate(axes):
        if i < len(sampled_images):
            record = sampled_images[i]
            img_path = get_project_root() / record['relative_path']
            img = cv2.imread(str(img_path))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img_rgb)
                ax.set_title(f"{record['class_name']}\n{record['width']}x{record['height']}")
        ax.axis('off')
        
    plt.tight_layout()
    plt.savefig(stats_dir / "sample_grid.png", dpi=config['reporting']['visuals']['dpi'])
    plt.close()
        
    # Recolectar estadísticas del sistema (hardware/OS)
    sys_info = {
        "os": platform.system(),
        "os_release": platform.release(),
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "total_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "pandas_version": pd.__version__
    }
    
    with open(stats_dir / "system_info.json", "w", encoding="utf-8") as f:
        json.dump(sys_info, f, indent=4)
        
    # Summary general
    summary = {
        "total_files_scanned": total_files_scanned,
        "total_valid_images": valid_count,
        "total_corrupted_images": len(corrupted_files),
        "total_non_image_files": len(non_image_files),
        "total_classes": len(classes),
        "classes_found": classes
    }
    with open(stats_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print(f"Análisis de dataset completado con éxito. Se escanearon {total_files_scanned} archivos y se detectaron {valid_count} imágenes válidas.")

if __name__ == "__main__":
    analyze_dataset()
