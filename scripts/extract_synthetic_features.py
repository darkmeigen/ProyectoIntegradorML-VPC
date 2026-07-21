import pandas as pd
import numpy as np
from pathlib import Path
import sys
import time

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.append(src_dir)

from vision.feature_extraction.preprocessing import apply_preprocessing_pipeline
from vision.feature_extraction.hog_extractor import extract_hog
from vision.feature_extraction.lbp_extractor import extract_spatial_lbp

def main():
    base_dir = Path.cwd()
    features_dir = base_dir / "data" / "experiments" / "balancing" / "features" / "oversampling"
    features_dir.mkdir(parents=True, exist_ok=True)
    
    orig_hog = pd.read_csv(base_dir / "data" / "features" / "features_hog.csv").set_index("image_id")
    orig_lbp = pd.read_csv(base_dir / "data" / "features" / "features_lbp.csv").set_index("image_id")
    
    seeds = [42, 52, 62]
    
    for s in seeds:
        print(f"\nExtrayendo características para Seed {s}...")
        manifest_path = base_dir / "data" / "experiments" / "balancing" / "oversampling" / f"seed_{s}" / f"augmentation_manifest_seed_{s}.csv"
        manifest_df = pd.read_csv(manifest_path)
        
        hog_rows = []
        lbp_rows = []
        
        for i, row in manifest_df.iterrows():
            img_id = row["image_id"]
            
            if not row["is_synthetic"]:
                # Es original, obtener de CSV original (su ID sigue siendo el original)
                hog_row = orig_hog.loc[img_id].to_dict()
                hog_row["image_id"] = img_id
                hog_row["class_name"] = row["class_name"]
                
                lbp_row = orig_lbp.loc[img_id].to_dict()
                lbp_row["image_id"] = img_id
                lbp_row["class_name"] = row["class_name"]
                
                hog_rows.append(hog_row)
                lbp_rows.append(lbp_row)
            else:
                # Es sintético, computar características
                img_path = base_dir / "data" / row["relative_path"]
                import cv2
                raw_img = cv2.imread(str(img_path))
                
                t0 = time.perf_counter()
                preprocessed = apply_preprocessing_pipeline(raw_img)
                
                # HOG
                t1 = time.perf_counter()
                my_hog = extract_hog(preprocessed)
                t_hog = (time.perf_counter() - t1) * 1000
                
                h_row = {"image_id": img_id, "clase": row["class_id"], "label": 1 if row["class_id"] != 3 else 0, "time_ms": t_hog, "class_name": row["class_name"]}
                for idx, val in enumerate(my_hog):
                    h_row[f"hog_{idx}"] = val
                hog_rows.append(h_row)
                
                # LBP
                t1 = time.perf_counter()
                my_lbp = extract_spatial_lbp(preprocessed)
                t_lbp = (time.perf_counter() - t1) * 1000
                
                l_row = {"image_id": img_id, "clase": row["class_id"], "label": 1 if row["class_id"] != 3 else 0, "time_ms": t_lbp, "class_name": row["class_name"]}
                for idx, val in enumerate(my_lbp):
                    l_row[f"lbp_{idx}"] = val
                lbp_rows.append(l_row)
                
        # Crear DataFrames
        df_hog_new = pd.DataFrame(hog_rows)
        # Drop temporary class_name
        df_hog_new = df_hog_new.drop(columns=["class_name"])
        # Ensure column order matches original
        df_hog_new = df_hog_new[["image_id", "clase", "label", "time_ms"] + [f"hog_{i}" for i in range(8100)]]
        
        df_lbp_new = pd.DataFrame(lbp_rows)
        df_lbp_new = df_lbp_new.drop(columns=["class_name"])
        df_lbp_new = df_lbp_new[["image_id", "clase", "label", "time_ms"] + [f"lbp_{i}" for i in range(160)]]
        
        # Guardar
        out_hog = features_dir / f"features_hog_augmented_seed_{s}.csv"
        out_lbp = features_dir / f"features_lbp_augmented_seed_{s}.csv"
        
        df_hog_new.to_csv(out_hog, index=False)
        df_lbp_new.to_csv(out_lbp, index=False)
        
        # Validaciones formales
        assert df_hog_new.shape[1] == 8104
        assert df_lbp_new.shape[1] == 164
        assert len(df_hog_new) == 784
        assert not df_hog_new.isna().any().any(), "Hay NaNs en HOG"
        assert not df_lbp_new.isna().any().any(), "Hay NaNs en LBP"
        
        print(f"Seed {s} guardada: HOG ({df_hog_new.shape}), LBP ({df_lbp_new.shape})")

if __name__ == "__main__":
    main()
