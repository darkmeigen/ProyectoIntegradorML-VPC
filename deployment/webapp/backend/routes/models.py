from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from typing import Dict, Any
from pathlib import Path

from services.model_registry import registry_service
from services.results_service import results_service
from utils.metrics_reader import read_metrics_artifact
from config import RESULTS_DIR

router = APIRouter(prefix="/models", tags=["models"])

@router.get("/")
async def get_models():
    return registry_service.get_all_models()

@router.get("/sam_v2_face_crop/seeds")
async def get_sam_v2_seeds():
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("metrics_path"):
        return None
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["metrics_path"]
    res = read_metrics_artifact(path)
    if res["success"]:
        records = res["records"]
        for row in records:
            if isinstance(row, dict) and "Recall Minimo" in row:
                row.setdefault("Recall mínimo", row["Recall Minimo"])
        return records
    return None

@router.get("/sam_v2_face_crop/context-robustness")
async def get_sam_v2_context_robustness():
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("context_robustness_path"):
        return None
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["context_robustness_path"]
    res = read_metrics_artifact(path)
    if res["success"]:
        records = res["records"]
        for row in records:
            if not isinstance(row, dict):
                continue
            if "% Cambios vs Orig" in row and "Cambios vs Original (%)" not in row:
                row["Cambios vs Original (%)"] = row["% Cambios vs Orig"]
            if "Entropia media" in row and "Entropia Media" not in row:
                row["Entropia Media"] = row["Entropia media"]
        return records
    return None

@router.get("/sam_v2_face_crop/external-comparison")
async def get_sam_v2_external_comparison():
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("external_comparison_path"):
        return None
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["external_comparison_path"]
    res = read_metrics_artifact(path)
    if res["success"]:
        records = res["records"]
        if isinstance(records, dict) and isinstance(records.get("evaluations"), list):
            normalized = []
            for row in records["evaluations"]:
                v1 = row.get("A_SAM_v1_Full", {})
                v2 = row.get("C_SAM_v2_Crop", {})
                v1_probs = v1.get("probabilities") or []
                v2_probs = v2.get("probabilities") or []
                normalized.append({
                    "image_name": row.get("file_name"),
                    "sam_v1_original_pred": v1.get("class_name"),
                    "sam_v1_original_conf": max(v1_probs) if v1_probs else None,
                    "sam_v2_crop_pred": v2.get("class_name"),
                    "sam_v2_crop_conf": max(v2_probs) if v2_probs else None,
                    "class_changed": bool(row.get("Changed_v1_to_v2"))
                })
            return normalized
        return records
    return None

@router.get("/{model_id}")
async def get_model_details(model_id: str):
    info = registry_service.get_model_info(model_id)
    if not info:
        raise HTTPException(status_code=404, detail="Model not found")
        
    metrics = results_service.get_model_metrics(model_id)
    
    return {
        "info": info,
        "metrics": metrics,
        "assets": {
            "confusion_matrix": f"/api/assets/{model_id}_cm"
        }
    }

@router.get("/{model_id}/comparison/{target_id}")
async def get_model_comparison(model_id: str, target_id: str):
    if model_id == "sam_v2_face_crop" and target_id == "sam-v1":
        info = registry_service.get_model_info(model_id)
        if not info or not info.get("comparison_path"):
            raise HTTPException(status_code=404, detail="Comparison not available")
            
        from config import BASE_DIR
        comp_path = Path(BASE_DIR) / info["comparison_path"]
        res = read_metrics_artifact(comp_path)
        if res["success"]:
            return res["records"]
        return None
        
    comp = results_service.get_comparison(model_id, target_id)
    if not comp:
        raise HTTPException(status_code=404, detail="Models or metrics not found for comparison")
    return comp

