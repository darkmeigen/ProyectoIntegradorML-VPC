import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pathlib import Path
from datetime import datetime

from routes import models, prediction, vision, temp_assets, clustering
from services.model_registry import registry_service
from services.temp_assets_service import temp_assets as temp_assets_cache
from config import RESULTS_DIR, BASE_DIR

app = FastAPI(title="Proyecto Integrador Segundo Parcial API")

# Configure CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production this would be restricted
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(models.router, prefix="/api")
app.include_router(prediction.router, prefix="/api")
app.include_router(vision.router, prefix="/api")
app.include_router(temp_assets.router, prefix="/api")
app.include_router(clustering.router, prefix="/api")

@app.get("/api/health")
async def health_check():
    # Check SAM v1
    sam_v1_info = registry_service.get_model_info("sam_seed_52")
    sam_v1_status = {
        "registered": sam_v1_info is not None,
        "loaded": registry_service.sam_loaded,
        "inference_available": sam_v1_info.get("inference_available", False) if sam_v1_info else False
    }
    
    # Check SAM v2
    sam_v2_info = registry_service.get_model_info("sam_v2_face_crop")
    sam_v2_status = {
        "registered": sam_v2_info is not None,
        "artifact_exists": (sam_v2_info and (Path(BASE_DIR) / sam_v2_info.get("artifact_path", "")).exists()),
        "inference_available": sam_v2_info.get("inference_available", False) if sam_v2_info else False,
        "inference_audit_status": sam_v2_info.get("inference_audit_status", "pending") if sam_v2_info else "pending",
        "loaded": getattr(registry_service, 'sam_v2_loaded', False),
        "last_error": None
    }
    
    mtcnn_status = {
        "loaded": getattr(registry_service, 'mtcnn_loaded', False)
    }
        
    return {
        "api": "online",
        "sam_v1": sam_v1_status,
        "sam_v2": sam_v2_status,
        "mtcnn": mtcnn_status,
        "temporary_crop_cache": temp_assets_cache.get_stats(),
        "version": "1.0.0",
        "server_time": datetime.utcnow().isoformat()
    }

@app.get("/api/assets/{asset_id}")
async def get_asset(asset_id: str):
    """
    Secure endpoint to serve confusion matrices and graphics.
    It resolves the asset ID based on the registry to prevent arbitrary path traversal.
    """
    if asset_id.endswith("_cm"):
        model_id = asset_id[:-3]
        info = registry_service.get_model_info(model_id)
        if not info:
            raise HTTPException(status_code=404, detail="Model not found")
        
        path_str = info.get("confusion_matrix_path")
        if not path_str:
            raise HTTPException(status_code=404, detail="Asset path not defined")
            
        real_path = RESULTS_DIR / path_str.replace("results/", "")
        if real_path.exists() and real_path.is_file():
            return FileResponse(str(real_path))
            
    raise HTTPException(status_code=404, detail="Asset not found")

from fastapi.staticfiles import StaticFiles
from config import BASE_DIR, RESULTS_DIR

# Mount frontend
frontend_dir = Path(BASE_DIR) / "deployment" / "webapp" / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
