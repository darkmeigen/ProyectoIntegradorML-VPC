import json
import pandas as pd
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parents[3]
    meta_dir = base_dir / 'data' / 'metadata'
    
    with open(meta_dir / 'class_mapping.json', 'r') as f:
        class_mapping = json.load(f)
        
    df_catalog = pd.read_csv(meta_dir / 'dataset_catalog.csv')
    df_split = pd.read_csv(meta_dir / 'split.csv')
    
    results = []
    
    for cls_name, cls_id in class_mapping.items():
        # Softmax index is the class_id itself (0 to 3)
        cat_count = len(df_catalog[df_catalog['clase'] == cls_id])
        train_count = len(df_split[(df_split['class_id'] == cls_id) & (df_split['split'] == 'train')])
        val_count = len(df_split[(df_split['class_id'] == cls_id) & (df_split['split'] == 'validation')])
        test_count = len(df_split[(df_split['class_id'] == cls_id) & (df_split['split'] == 'test')])
        
        # Consistent mapping?
        # Check if any record in split has class_id but a different class_name
        split_names = df_split[df_split['class_id'] == cls_id]['class_name'].unique()
        is_consistent = (len(split_names) == 1 and split_names[0] == cls_name)
        
        res = {
            "class_id": cls_id,
            "class_name": cls_name,
            "softmax_index": cls_id,
            "splits": {
                "train": train_count,
                "validation": val_count,
                "test": test_count,
                "total_in_catalog": cat_count
            },
            "mapping_validation": "OK" if is_consistent else "FAILED"
        }
        results.append(res)
        
    out_dir = base_dir / 'results' / 'cnn' / 'logs'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with open(out_dir / 'class_mapping_validation.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("[OK] Validación de mapeo generada en results/cnn/logs/class_mapping_validation.json")

if __name__ == "__main__":
    main()
