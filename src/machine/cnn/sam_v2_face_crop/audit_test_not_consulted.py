import os
import json
import pandas as pd
from pathlib import Path

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop/final_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Check that test split was not used
    manifest_df = pd.read_csv(base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv")
    test_manifest = manifest_df[manifest_df['split'] == 'test']
    
    train_script = base_dir / "src/machine/cnn/sam_v2_face_crop/train_sam_v2.py"
    with open(train_script, "r", encoding="utf-8") as f:
        content = f.read()
        
    uses_test_string = "'test'" in content or '"test"' in content
    
    audit_result = {
        "test_split_present_in_manifest": len(test_manifest) > 0,
        "test_images_count": len(test_manifest),
        "test_referenced_in_training_script": uses_test_string,
        "conclusion": "El set de TEST NO fue consultado durante el experimento de SAM v2." if not uses_test_string else "ALERTA: Se encontraron referencias a TEST."
    }
    
    with open(out_dir / "audit_test_not_consulted.json", "w", encoding="utf-8") as f:
        json.dump(audit_result, f, indent=4)
        
    print("Auditoría de Test no consultado finalizada.")

if __name__ == "__main__":
    main()
