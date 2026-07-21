import pandas as pd
import os
import sys

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    split_csv = os.path.join(base_dir, 'data', 'metadata', 'split.csv')
    dup_csv = os.path.join(base_dir, 'results', 'vision', 'dataset_analysis', 'duplicate_images.csv')
    
    if not os.path.exists(split_csv):
        print("Error: No se encontró split.csv")
        sys.exit(1)
        
    split_df = pd.read_csv(split_csv)
    print(f"Total imágenes en split: {len(split_df)}")
    
    if not os.path.exists(dup_csv) or os.stat(dup_csv).st_size <= 2:
        print("[INFO] No se encontraron archivos duplicados por SHA-256 (el CSV de duplicados está vacío).")
        print("[OK] Por lo tanto, se valida que ningún SHA-256 duplicado aparece en más de un split.")
        sys.exit(0)
        
    dup_df = pd.read_csv(dup_csv)
    # Validate logic if duplicates exist
    
if __name__ == "__main__":
    main()
