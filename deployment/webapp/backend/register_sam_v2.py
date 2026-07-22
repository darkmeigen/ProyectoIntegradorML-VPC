import os
import json
import hashlib
import pandas as pd
from pathlib import Path

def get_sha256(file_path):
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def main():
    base_dir = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parents[3]))
    metrics_path = base_dir / "results/cnn/experiments/sam_v2_face_crop/final_comparison/metrics_by_seed.csv"
    
    df = pd.read_csv(metrics_path)
    # Find best seed
    best_idx = df['F1 macro'].idxmax()
    best_seed = int(df.loc[best_idx, 'Seed'])
    best_stage = df.loc[best_idx, 'Etapa seleccionada']
    best_epoch = df.loc[best_idx, 'Mejor epoca']
    
    print(f"Mejor seed encontrada: {best_seed}")
    
    # Check model path
    if best_stage == "Etapa 2":
        model_name = "stage_2_best.keras"
    else:
        model_name = "stage_1_best.keras"
        
    model_path = base_dir / f"results/cnn/experiments/sam_v2_face_crop/seed_{best_seed}/{model_name}"
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return
        
    sha256 = get_sha256(model_path)
    
    # Inventory files
    results_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop"
    cm_path = results_dir / "comparison/best_seed_confusion_matrix.png"
    aggregated_path = results_dir / "final_comparison/aggregated_metrics.csv"
    comparison_path = results_dir / "final_comparison/sam_v1_vs_sam_v2.csv"
    robustness_path = results_dir / "context_robustness/context_robustness_metrics.csv"
    external_path = results_dir / "external_comparison/external_evaluation.json"
    manifest_path = base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv"
    pipeline_path = results_dir / "crop_pipeline_config.json"
    audit_path = results_dir / "final_comparison/audit_test_not_consulted.json"
    stats_path = results_dir / "crop_statistics_by_class.csv"
    
    def rel_path(p):
        return str(p.relative_to(base_dir)).replace("\\", "/") if p.exists() else None
    
    registry_entry = {
        "name": "S.A.M. v2 — Face Crop",
        "short_name": "S.A.M. v2",
        "family": "cnn",
        "architecture": "VGG16",
        "version": "face_crop",
        "status": "experiment_not_selected",
        "display_enabled": True,
        "analysis_available": True,
        "comparison_available": True,
        "inference_available": False,
        "inference_audit_status": "pending",
        "default_model": False,
        "artifact": rel_path(model_path),
        "sha256": sha256,
        "selected_seed": best_seed,
        "selected_stage": best_stage,
        "selected_epoch": int(best_epoch),
        "metrics_path": rel_path(metrics_path),
        "aggregated_metrics_path": rel_path(aggregated_path),
        "comparison_path": rel_path(comparison_path),
        "confusion_matrix_path": rel_path(cm_path),
        "context_robustness_path": rel_path(robustness_path),
        "external_comparison_path": rel_path(external_path),
        "crop_manifest_path": rel_path(manifest_path),
        "crop_pipeline_config_path": rel_path(pipeline_path),
        "crop_statistics_path": rel_path(stats_path),
        "audit_test_path": rel_path(audit_path),
        "class_order": [
            "Afro-ecuadorians",
            "European descendants",
            "Indigenous",
            "Mestizos"
        ],
        "input_size": [224, 224],
        "face_detector": "MTCNN",
        "crop_margin": 0.20,
        "padding_mode": "REFLECT",
        "resize_method": "tensorflow_bilinear",
        "preprocessing": "vgg16",
        "selected_for_production": False
    }
    
    # Load registry
    registry_path = base_dir / "deployment/webapp/config/models_registry.json"
    with open(registry_path, "r", encoding="utf-8") as f:
        registry = json.load(f)
        
    registry["sam_v2_face_crop"] = registry_entry
    
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)
        
    print("models_registry.json actualizado con SAM v2.")

if __name__ == "__main__":
    main()
