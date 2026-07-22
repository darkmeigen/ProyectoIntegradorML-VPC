import json
import pandas as pd
from pathlib import Path
from src.machine.cnn.mobilenetv2_friend.config import PROJECT_ROOT, METADATA_DIR, PROCESSED_DIR, DATA_INTEGRITY_AUDIT_PATH

def audit_data_integrity():
    split_path = METADATA_DIR / "split.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"No se encontró split.csv en {split_path}")
        
    df_split = pd.read_csv(split_path)
    
    train_ids = df_split[df_split['split'] == 'train']['image_id'].tolist()
    val_ids = df_split[df_split['split'] == 'validation']['image_id'].tolist()
    test_ids = df_split[df_split['split'] == 'test']['image_id'].tolist()
    
    train_set = set(train_ids)
    val_set = set(val_ids)
    
    intersection = train_set.intersection(val_set)
    duplicates = len(train_ids) != len(train_set) or len(val_ids) != len(val_set)
    classes = df_split['class_name'].nunique()
    
    # Verificar existencia en procesados CLAHE
    missing_train = []
    for img_id in train_ids:
        if not (PROCESSED_DIR / f"{img_id}_clahe.png").exists():
            missing_train.append(img_id)
            
    missing_val = []
    for img_id in val_ids:
        if not (PROCESSED_DIR / f"{img_id}_clahe.png").exists():
            missing_val.append(img_id)
            
    audit_results = {
        "split_file": str(split_path),
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "test_count": len(test_ids),
        "train_val_intersection": len(intersection),
        "duplicates_in_train_val": duplicates,
        "classes_count": classes,
        "test_loaded_in_generators": False,
        "missing_clahe_train_files": len(missing_train),
        "missing_clahe_val_files": len(missing_val)
    }
    
    DATA_INTEGRITY_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA_INTEGRITY_AUDIT_PATH, 'w', encoding='utf-8') as f:
        json.dump(audit_results, f, indent=2)
        
    return audit_results

if __name__ == "__main__":
    audit_data_integrity()
