import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pathlib import Path
from datetime import datetime

from routes import models, prediction, vision
from services.model_registry import registry_service
from config import RESULTS_DIR

app = FastAPI(title="Proyecto Integrador ML-VCP API")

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

@app.get("/api/health")
async def health_check():
    sam_status = "no cargado"
    if registry_service.sam_loaded:
        sam_status = "cargado y listo"
    elif registry_service.sam_error:
        sam_status = f"error: {registry_service.sam_error}"
        
    return {
        "status": "API activa",
        "version": "1.0.0",
        "registry_loaded": bool(registry_service.registry),
        "sam_model_status": sam_status,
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
