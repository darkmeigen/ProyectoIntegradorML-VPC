from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from typing import Dict, Any, List
from pathlib import Path
import json

from services.clustering_service import clustering_service
from config import BASE_DIR

router = APIRouter(prefix="/clustering", tags=["clustering"])

@router.get("/summary")
async def get_summary():
    data = clustering_service.get_summary()
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data

@router.get("/cells")
async def get_cells():
    data = clustering_service.get_cells()
    if isinstance(data, dict) and "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data

@router.get("/notebook-info")
async def get_notebook_info():
    audit_path = Path(BASE_DIR) / "audits" / "clustering" / "notebook_original_audit.json"
    if not audit_path.exists():
        raise HTTPException(status_code=404, detail="Audit info not found")
    with open(audit_path, "r", encoding="utf-8") as f:
        return json.load(f)

@router.get("/figures/{filename}")
async def get_figure(filename: str):
    fig_path = Path(BASE_DIR) / "data" / "clustering" / "figures" / filename
    if not fig_path.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(str(fig_path))

@router.get("/tables/{filename}")
async def get_table(filename: str):
    table_path = Path(BASE_DIR) / "data" / "clustering" / "tables" / filename
    if not table_path.exists():
        raise HTTPException(status_code=404, detail="Table not found")
    return FileResponse(str(table_path))
