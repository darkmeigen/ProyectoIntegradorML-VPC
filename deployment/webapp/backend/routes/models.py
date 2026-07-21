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
    comp = results_service.get_comparison(model_id, target_id)
    if not comp:
        raise HTTPException(status_code=404, detail="Models or metrics not found for comparison")
    return comp
