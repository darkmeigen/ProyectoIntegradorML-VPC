import pandas as pd
import numpy as np
from pathlib import Path

def calculate_padding_percentage(row):
    if row['detection_status'] == 'Rechazado':
        return 0.0, False
        
    w = row['bbox_width']
    h = row['bbox_height']
    x = row['bbox_x']
    y = row['bbox_y']
    img_w = row['original_width']
    img_h = row['original_height']
    margin_ratio = row['margin_percentage'] / 100.0
    
    cx = x + w / 2
    cy = y + h / 2
    
    max_side = max(w, h)
    side_length = int(max_side * (1 + margin_ratio * 2))
    half_side = side_length // 2
    
    x1 = int(cx - half_side)
    y1 = int(cy - half_side)
    x2 = int(cx + half_side)
    y2 = int(cy + half_side)
    
    pad_top = max(0, -y1)
    pad_bottom = max(0, y2 - img_h)
    pad_left = max(0, -x1)
    pad_right = max(0, x2 - img_w)
    
    total_pad_pixels = (pad_top + pad_bottom) * side_length + (pad_left + pad_right) * side_length - (pad_top+pad_bottom)*(pad_left+pad_right)
    total_area = side_length * side_length
    
    pad_percentage = (total_pad_pixels / total_area) * 100 if total_area > 0 else 0
    needed_padding = (pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0)
    
    return pad_percentage, needed_padding

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    manifest_path = base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv"
    
    df = pd.read_csv(manifest_path)
    
    stats_list = []
    
    for cls in df['clase'].unique():
        cls_df = df[df['clase'] == cls]
        
        total = len(cls_df)
        rejected = len(cls_df[cls_df['detection_status'] == 'Rechazado'])
        fallo_prop = (rejected / total) * 100 if total > 0 else 0
        
        valid_df = cls_df[cls_df['detection_status'] == 'Válido'].copy()
        
        # Calculate padding
        pad_results = valid_df.apply(calculate_padding_percentage, axis=1)
        valid_df['pad_percentage'] = [r[0] for r in pad_results]
        valid_df['needed_padding'] = [r[1] for r in pad_results]
        
        mean_area = valid_df['face_area_ratio'].mean()
        std_area = valid_df['face_area_ratio'].std()
        
        mean_conf = valid_df['detection_confidence'].mean()
        std_conf = valid_df['detection_confidence'].std()
        
        mean_pad = valid_df['pad_percentage'].mean()
        prop_pad = (valid_df['needed_padding'].sum() / len(valid_df)) * 100 if len(valid_df) > 0 else 0
        
        mean_w = valid_df['original_width'].mean()
        mean_h = valid_df['original_height'].mean()
        
        stats_list.append({
            "Clase": cls,
            "Total": total,
            "Rechazos": rejected,
            "Proporción de Fallos (%)": fallo_prop,
            "Media Área Facial (%)": mean_area,
            "Desv. Área Facial": std_area,
            "Media Confianza": mean_conf,
            "Desv. Confianza": std_conf,
            "Media Padding Aplicado (%)": mean_pad,
            "Prop. Imágenes c/ Padding (%)": prop_pad,
            "Media Ancho Orig": mean_w,
            "Media Alto Orig": mean_h
        })
        
    stats_df = pd.DataFrame(stats_list)
    out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "crop_statistics_by_class.csv"
    
    stats_df.to_csv(out_path, index=False)
    print(f"Estadísticas de recorte guardadas en {out_path}")
    print(stats_df)

if __name__ == "__main__":
    main()
