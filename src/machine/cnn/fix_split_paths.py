import os
import pandas as pd
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parents[3]
    split_csv_path = base_dir / 'data' / 'metadata' / 'split.csv'
    
    df = pd.read_csv(split_csv_path)
    
    # Check if 'original_path' exists. If not, relative_path might be the old absolute path.
    if 'original_path' not in df.columns:
        df['original_path'] = df['relative_path']
        
    valid_paths = 0
    missing_paths = 0
    total = len(df)
    
    new_relative_paths = []
    
    for _, row in df.iterrows():
        # old absolute path e.g. C:\Users\Christian\Downloads\8266730\Mestizos\Mestizos\004_134.jpg
        old_path = str(row['original_path']).replace('\\', '/')
        parts = old_path.split('/')
        if len(parts) >= 3:
            # relative like "Mestizos/Mestizos/004_134.jpg"
            rel_path = f"{parts[-3]}/{parts[-2]}/{parts[-1]}"
        else:
            rel_path = old_path
            
        new_relative_paths.append(rel_path)
        
        full_path = base_dir / 'data' / 'raw' / rel_path
        if full_path.exists():
            valid_paths += 1
        else:
            missing_paths += 1
            print(f"[ERROR] No existe: {full_path}")
            
    df['relative_path'] = new_relative_paths
    
    # Reordenar columnas para legibilidad
    cols = ['image_id', 'relative_path', 'original_path', 'class_name', 'class_id', 'split']
    df = df[[c for c in cols if c in df.columns]]
    
    df.to_csv(split_csv_path, index=False)
    
    print(f"Total comprobado: {total}")
    print(f"Rutas válidas: {valid_paths}")
    print(f"Rutas inexistentes: {missing_paths}")

if __name__ == "__main__":
    main()
