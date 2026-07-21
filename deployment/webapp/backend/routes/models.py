from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from typing import Dict, Any
from pathlib import Path

from services.model_registry import registry_service
from services.results_service import results_service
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
    import pandas as pd
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["metrics_path"]
    if path.exists():
        return pd.read_csv(path).to_dict(orient="records")
    return None

@router.get("/sam_v2_face_crop/context-robustness")
async def get_sam_v2_context_robustness():
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("context_robustness_path"):
        return None
    import pandas as pd
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["context_robustness_path"]
    if path.exists():
        return pd.read_csv(path).to_dict(orient="records")
    return None

@router.get("/sam_v2_face_crop/external-comparison")
async def get_sam_v2_external_comparison():
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("external_comparison_path"):
        return None
    import json
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["external_comparison_path"]
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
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
            
        import pandas as pd
        from config import BASE_DIR
        comp_path = Path(BASE_DIR) / info["comparison_path"]
        if comp_path.exists():
            df = pd.read_csv(comp_path)
            return df.to_dict(orient="records")
        return None
        
    comp = results_service.get_comparison(model_id, target_id)
    if not comp:
        raise HTTPException(status_code=404, detail="Models or metrics not found for comparison")
    return comp

@router.get("/sam_v2_face_crop/seeds")
async def get_sam_v2_seeds():
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("metrics_path"):
        return None
    import pandas as pd
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["metrics_path"]
    if path.exists():
        return pd.read_csv(path).to_dict(orient="records")
    return None

@router.get("/sam_v2_face_crop/context-robustness")
async def get_sam_v2_context_robustness():
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("context_robustness_path"):
        return None
    import pandas as pd
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["context_robustness_path"]
    if path.exists():
        return pd.read_csv(path).to_dict(orient="records")
    return None

@router.get("/sam_v2_face_crop/external-comparison")
async def get_sam_v2_external_comparison():
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("external_comparison_path"):
        return None
    import json
    from config import BASE_DIR
    path = Path(BASE_DIR) / info["external_comparison_path"]
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None
